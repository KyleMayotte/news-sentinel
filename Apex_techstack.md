# Tech Stack

Component	Technology
Backend	Node.js 18+, Express.js 4.x
Mobile	React Native 0.72+ (iOS-first with limited Android support)
Database	PostgreSQL 15+ with pgvector 0.5+ and TimescaleDB extensions
AI/ML	Google Gemini API, Python 3.9+, XGBoost, TensorFlow
Background Jobs	node-schedule (in-process)
Authentication	JWT (jsonwebtoken)
Push Notifications	Firebase Cloud Messaging
Health Integration	Apple HealthKit (iOS), Family Controls (iOS)

AI and Agentic features:

# MaxOut Agentic Architecture — Technical Summary

---

## 1. Orchestration Topology: Single-Agent System with Specialized LLM Call Sites

The system has a **single-agent loop**, not a centralized multi-agent system. The core flow:

```
POST /api/assistant/chat
  → AssistantController.chat()
    → AIService.chat()                    # single entry point
      ├─ isEmailQuery() regex routing
      │   ├─ YES → handleEmailChat()      # tool-calling path (tool_choice: 'auto')
      │   └─ NO  → generateContextualResponse()  # RAG + 8-layer context path
      └─ Single LLM: google/gemini-2.0-flash-001 via OpenRouter
```

There is **no router LLM delegating to worker LLMs**. The routing is hardcoded regex (`isEmailQuery()` at `ai.service.ts:451-478`), not LLM-decided. All AI calls hit the same model. Other LLM-using services (goal parsing, task generation, verification, onboarding assessment) are **helper services** invoked by controllers — they don't form an agent graph or communicate with each other.

The DSPy task generator (`backend/src/services/dspy/task_generator/generator.py`) uses a `PlanDayStructure → GenerateTasks` two-stage pipeline, but runs as a subprocess, not a concurrent agent.

**Classification per GAIA/Scaling Agents terminology:** Single-Agent + Tool Use. No orchestrator/worker delegation, no inter-agent message passing.

---

## 2. Tool Granularity: 8 Atomic MCP Tools

All tools are atomic API wrappers over Google Workspace. No broad reasoning tools.

| Tool | Type | Service |
|------|------|---------|
| `gmail_search` | Atomic read | Gmail API |
| `gmail_create_draft` | Atomic write | Gmail API |
| `gmail_send_draft` | Atomic write (guarded) | Gmail API |
| `tone_analyze` | Atomic read (cached 15m) | Gmail API |
| `workspace_create_document` | Atomic write | Google Docs API |
| `workspace_create_meeting` | Atomic write | Google Calendar API |
| `workspace_share_document` | Atomic write | Google Drive API |
| `workspace_list_documents` | Atomic read | Google Drive API |

Tools are loaded dynamically at runtime via `MCPClientService.listTools()` and converted to OpenAI function-calling format (`ai.service.ts:574-581`). The MCP server runs over stdio transport (`backend/mcp-server/src/index.ts`). Schemas are validated with Zod (`backend/mcp-server/src/tools/schemas.ts`).

Safety: `gmail_send_draft` requires `userConfirmed: true` before execution.

---

## 3. Memory Architecture: 3-Tier Persistent Memory + Self-Evolving Learning

### Tier 1 — Vector Memory (Semantic)
- **Table:** `memory_vectors` with pgvector (768-dim Gemini `text-embedding-004`)
- **Types:** `conversation | decision | preference | constraint | pattern`
- **Retrieval:** Two-phase — top-50 candidates → weighted re-ranking:
  `0.4×similarity + 0.3×importance + 0.2×recency + 0.1×access_frequency`
- **Decay:** 30-day half-life exponential on recency
- **File:** `backend/src/services/memory/vector-memory.service.ts`

### Tier 2 — Knowledge Graph (Structural)
- **Tables:** `entities` + `relationships`
- **Entity types:** USER, GOAL, TASK, PERSON, PROJECT, SKILL, HABIT, INJURY, CONSTRAINT (12 total)
- **Relationship types:** HAS_GOAL, CONTRIBUTES_TO, BLOCKS, AFFECTS, PRECEDES, etc. (10 total)
- **Traversal:** Recursive CTE up to 3 hops with cycle prevention
- **Decay:** Unused relationships lose 5%/week, pruned at strength < 0.1
- **File:** `backend/src/services/memory/graph-memory.service.ts`

### Tier 3 — Time-Series Memory (Behavioral)
- **Table:** `behavioral_events` (TimescaleDB hypertable, 7-day compression)
- **Events:** `task_completed | task_skipped | energy_reported | focus_started | context_switch | goal_progress`
- **Analysis:** Granger causality testing (sleep → energy, exercise → productivity, etc.), p < 0.05
- **File:** `backend/src/services/memory/time-series-memory.service.ts`

### Self-Evolving Module
- **File:** `backend/src/services/memory/memory-learning.service.ts`
- Memories used in AI responses get boosted: `importance × 1.05`
- Unused memories decay: `importance × 0.98`
- Audit trail in `memory_learning_events` table
- Nightly maintenance jobs: decay/archive (3 AM), pattern detection (4 AM), causal analysis (weekly Sunday 2 AM)

### 8-Layer Context Assembly
All tiers feed into a parallel assembly pipeline (`context-assembly.service.ts`):

| Layer | Source | Content |
|-------|--------|---------|
| 1 | `conversations` | Last 10 messages |
| 2 | `tasks`, `energy_checkins` | 48h behavior + completion rate |
| 3 | `memory_vectors` | Semantic search top-K |
| 4 | `entities`, `relationships` | Knowledge graph traversal |
| 5 | `behavioral_events` | Temporal patterns + energy forecast |
| 6 | `user_goals` | Active goals by pillar |
| 7 | `user_profiles` | Persona, constraints, injuries |
| 8 | `causal_relationships` | Predictions + optimal time windows |

5-minute TTL cache. All layers assembled via `Promise.all()`.

---

## 4. System Prompt (Main Agent)

The primary agent prompt is built in `generateContextualResponse()` at `ai.service.ts:68-197`. Composed dynamically:

```
{PERSONA_VOICE}  ← One of PAL / ACE / ZEN (selected during onboarding)

LEARNED USER PREFERENCES (adjust your communication style):
- Directness: {0-1} (0=very gentle/indirect, 1=very direct/blunt)
- Encouragement level: {0-1} (0=minimal praise, 1=enthusiastic celebration)
- Data/stats usage: {0-1} (0=avoid numbers, 1=data-heavy)

COMPLETE USER CONTEXT:
{context.narrative}           ← synthesized from 8-layer assembly

RELEVANT MEMORIES:
{context.layers.layer3}       ← vector search results

RELATED ENTITIES & RELATIONSHIPS:
{context.layers.layer4}       ← knowledge graph

ACTIVE GOALS:
{context.layers.layer6}

CONSTRAINTS:
{context.layers.layer7}       ← injuries, hard rules

CONVERSATION HISTORY:
{last 5 messages}

USER MESSAGE: {message}

IMPORTANT:
1. Use ALL context above to provide a deeply personalized response
2. Demonstrate you remember everything about the user
3. Reference specific memories, goals, and patterns when relevant
4. Acknowledge constraints and preferences
5. Use your persona voice consistently
```

### Persona Voices (`ai.service.ts:31-57`)

- **PAL** (Personal Autonomous Liaison) — "warm, encouraging friend who also holds you accountable" — uses "we"/"together", calls out slacking directly
- **ACE** (Assistant for Coordinated Execution) — "confident, direct coach" — uses "crush it"/"dominate", pushes for performance
- **ZEN** (Zero Effort Navigation) — "calm, mindful guide" — uses "breathe"/"flow", emphasizes sustainability

### Additional Specialized Prompts

| Service | File | Lines | Purpose |
|---------|------|-------|---------|
| Google Workspace | `ai.service.ts` | 483-541 | MCP tool instructions for Gmail/Docs/Calendar |
| Task Verification | `gemini-verification.service.ts` | 55-85 | Photo/proof verification for task completion |
| Instruction Generation | `instruction-generator.service.ts` | 140-219 | Hyper-specific step-by-step execution plans |
| Onboarding Assessment | `onboarding.service.ts` | 66-249 | Comprehensive life assessment from profile data |
| Schedule Parsing | `schedule-parser.service.ts` | 19-54 | Natural language → structured time blocks |
| Task Generation | `smart-task-generator.service.ts` | 50-83 | Context-aware daily task generation |

---

## 5. Architecture vs. Research Benchmarks

| Dimension | Current System | GAIA / "Scaling Agents" Recommendation |
|-----------|---------------|---------------------------------------|
| Topology | Single-agent + tool use | Multi-agent with specialized workers for complex reasoning chains |
| Tool scope | 8 atomic Google Workspace tools | Broader tool sets including code execution, web browsing, file I/O |
| Memory | 3-tier + self-evolving (strong) | Long-term memory with reflection is a key differentiator — we have this |
| Routing | Regex-based | LLM-based intent classification or hierarchical planning |
| Planning | DSPy 2-stage for tasks only | Explicit plan-then-execute loops with verification |