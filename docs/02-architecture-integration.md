# Document 2: Architecture and Integration

## Executive Summary

This document explores how NVIDIA Dynamo, SGLang, and LangChain integrate to form a cohesive, high-performance stack for LLM applications. We examine the three-layer architecture, data flow patterns, and the synergistic optimizations that emerge when these technologies work together.

**Key Concepts:**
- Three-layer stack: Application (LangChain) → Inference (SGLang) → Optimization (Dynamo)
- Each layer enhances the others through tight integration
- Data flows seamlessly from user requests to GPU execution and back
- Combined optimizations achieve 4-8x performance gains
- Synergistic effects multiply individual benefits

---

## Table of Contents

1. [The Three-Layer Stack](#the-three-layer-stack)
2. [Component Integration](#component-integration)
3. [Data Flow Patterns](#data-flow-patterns)
4. [Optimization Synergy](#optimization-synergy)
5. [Request Flow Examples](#request-flow-examples)

---

## The Three-Layer Stack

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                         │
│  ┌───────────────────────────────────────────────────────┐  │
│  │               LangChain Framework                      │  │
│  │  • Chains & Workflows    • Memory Management          │  │
│  │  • Agents & Tools        • Prompt Templates           │  │
│  │  • RAG Pipelines         • Output Parsers             │  │
│  └───────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │ API Calls
┌────────────────────────▼────────────────────────────────────┐
│                    INFERENCE LAYER                           │
│  ┌───────────────────────────────────────────────────────┐  │
│  │               SGLang Runtime Engine                    │  │
│  │  • Request Scheduling    • Continuous Batching        │  │
│  │  • RadixAttention Cache  • Structured Generation      │  │
│  │  • Memory Management     • Multi-Model Support        │  │
│  └───────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │ Compute Graph
┌────────────────────────▼────────────────────────────────────┐
│                  OPTIMIZATION LAYER                          │
│  ┌───────────────────────────────────────────────────────┐  │
│  │            NVIDIA Dynamo Compiler/Runtime              │  │
│  │  • Graph Optimization    • Kernel Fusion              │  │
│  │  • TensorRT Integration  • Memory Planning            │  │
│  │  • CUDA Optimization     • Multi-GPU Orchestration    │  │
│  └───────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   HARDWARE LAYER                             │
│              NVIDIA GPU (A100, H100, etc.)                   │
└─────────────────────────────────────────────────────────────┘
```

### Layer Responsibilities

#### Application Layer (LangChain)

**Primary Role**: Orchestrate complex LLM workflows and manage application state

**Key Responsibilities:**
- **Workflow Management**: Chain multiple LLM calls together
- **State Management**: Maintain conversation context and memory
- **Tool Integration**: Connect LLMs to external systems (databases, APIs, calculators)
- **Prompt Engineering**: Template and format prompts for optimal results
- **Output Processing**: Parse and validate LLM responses

**Abstraction Level**: High-level business logic and application requirements

**Example Responsibilities**:
- User asks question → retrieve relevant documents → construct RAG prompt → parse response
- Multi-turn conversation → maintain history → inject context → manage memory
- Agent decides to use tool → format tool call → execute → incorporate result

#### Inference Layer (SGLang)

**Primary Role**: Execute model inference efficiently at scale

**Key Responsibilities:**
- **Request Scheduling**: Queue and prioritize incoming requests
- **Batching**: Group requests for efficient GPU utilization
- **Memory Management**: Manage KV cache with RadixAttention
- **Generation Control**: Enforce structured output constraints
- **Multi-Request Coordination**: Balance fairness and throughput

**Abstraction Level**: Model execution and resource management

**Example Responsibilities**:
- Batch 32 concurrent requests → execute single forward pass → distribute results
- Detect shared prompt prefix → reuse cached KV states → save computation
- Enforce JSON schema → guide token selection → guarantee valid output

#### Optimization Layer (NVIDIA Dynamo)

**Primary Role**: Optimize computation graphs for maximum hardware efficiency

**Key Responsibilities:**
- **Graph Compilation**: Capture and analyze computation graphs
- **Kernel Fusion**: Combine operations to reduce memory transfers
- **Hardware Mapping**: Select optimal TensorRT kernels for GPU architecture
- **Memory Planning**: Coordinate memory allocation across layers
- **Multi-GPU Orchestration**: Distribute computation across GPUs

**Abstraction Level**: Hardware-specific optimizations and kernel execution

**Example Responsibilities**:
- Fuse attention operations → reduce 8 kernel launches to 1
- Map to TensorRT → use specialized H100 Tensor Cores
- Plan memory allocation → minimize fragmentation → maximize cache hits

---

## Disaggregated Serving Architecture

### Beyond Single-Node Deployment

While the three-layer stack operates efficiently on a single node, modern LLM serving increasingly requires **disaggregated architectures**—splitting inference workloads across multiple specialized nodes for better scalability, resource utilization, and cost efficiency.

**Why Disaggregation Matters:**
- **Model Size**: Models with 70B+ parameters often can't fit on a single GPU
- **Workload Separation**: Prefill (prompt processing) and decode (token generation) have different resource profiles
- **Elasticity**: Scale prefill and decode capacity independently based on demand
- **Cost Optimization**: Use different hardware tiers for different roles

### Disaggregated Inference Roles

In disaggregated serving, the inference workload splits into three primary roles:

```
┌─────────────────────────────────────────────────────────────┐
│                      ROUTER NODE                             │
│  • Request routing and load balancing                        │
│  • KV cache location tracking                                │
│  • Priority management                                       │
└──────────────────┬──────────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
┌──────────────────┐   ┌──────────────────┐
│  PREFILL NODE(S) │   │  DECODE NODE(S)  │
│  • Process full  │   │  • Generate      │
│    prompts       │   │    output tokens │
│  • Build initial │   │  • Autoregressive│
│    KV cache      │   │    generation    │
│  • High compute  │   │  • Lower compute │
│  • Parallel ops  │   │  • Sequential    │
└──────────────────┘   └──────────────────┘
```

#### Role 1: Router

**Responsibilities:**
- Accept incoming requests from applications
- Track which decode workers have capacity
- Route requests to appropriate prefill nodes
- Manage KV cache location metadata
- Implement priority and QoS policies

**Resource Profile:**
- Low compute requirements
- Moderate memory for routing metadata
- High network bandwidth
- Typical deployment: CPU-only nodes

#### Role 2: Prefill

**Responsibilities:**
- Process entire input prompt in parallel
- Build complete KV cache for input tokens
- Transfer KV cache to decode nodes
- Handle long-context prompts efficiently

**Resource Profile:**
- High compute (parallel attention)
- Large memory for long prompts
- Batch-friendly (many prompts at once)
- Typical deployment: High-memory GPUs (A100 80GB)

**Compute Characteristics:**
- Highly parallelizable (all tokens processed together)
- Memory-bound for long sequences
- Benefits from tensor parallelism
- Can batch many requests efficiently

#### Role 3: Decode

**Responsibilities:**
- Generate output tokens autoregressively
- Update KV cache incrementally per token
- Manage ongoing generation state
- Stream tokens back to router/client

**Resource Profile:**
- Moderate compute (sequential generation)
- Moderate memory per request
- Latency-sensitive (streaming)
- Typical deployment: Standard GPUs (A100 40GB, H100)

**Compute Characteristics:**
- Sequential (one token at a time per sequence)
- Latency-bound
- Benefits from continuous batching
- Needs fast KV cache access

### Grove: Kubernetes-Native Orchestration

**Grove** is NVIDIA's Kubernetes-native orchestration layer that makes disaggregated serving practical and manageable at scale.

#### What Grove Provides

**1. Declarative Configuration**

Grove allows operators to specify the entire serving topology declaratively:

```yaml
# Conceptual Grove configuration
apiVersion: grove.nvidia.com/v1
kind: LLMServingCluster
metadata:
  name: production-llm
spec:
  roles:
    - name: router
      replicas: 2
      resources:
        cpu: "8"
        memory: "32Gi"

    - name: prefill
      replicas: 4
      resources:
        nvidia.com/gpu: 2
        memory: "160Gi"
      dependencies:
        - router

    - name: decode
      replicas: 8
      resources:
        nvidia.com/gpu: 1
        memory: "80Gi"
      dependencies:
        - router
        - prefill
```

**2. Gang Scheduling**

Grove ensures that interdependent pods start **together** or not at all:

- **PodGangSet**: Groups of pods that must be co-scheduled
- **Startup Coordination**: Waits for all pods in gang to be ready
- **Failure Handling**: If one pod fails, entire gang can be rescheduled

**Why This Matters:**
```
Without Gang Scheduling:
Router starts → Prefill starts → Decode missing → Requests fail
(30-60 seconds of partial availability)

With Gang Scheduling:
All roles ready together → System available immediately
(Clean startup, no failed requests)
```

**3. PodCliques**

PodCliques represent groups of pods sharing a common workload or communication pattern:

```
Prefill Clique:
├─ prefill-0 (GPU 0-1)
├─ prefill-1 (GPU 2-3)
├─ prefill-2 (GPU 4-5)
└─ prefill-3 (GPU 6-7)
  All share same model, coordinate via NCCL
```

**Benefits:**
- Optimize network placement for high-bandwidth communication
- Share configuration and model weights
- Coordinate updates and scaling

**4. Topology-Aware Placement**

Grove understands both the physical topology and the communication patterns:

```
Physical Topology:
Rack 1: GPUs 0-7  (connected via NVLink)
Rack 2: GPUs 8-15 (connected via NVLink)
Inter-rack: InfiniBand

Grove Placement Strategy:
- Place prefill clique within single rack (minimize intra-clique latency)
- Place decode pods across racks (maximize aggregate capacity)
- Co-locate router with prefill leader (reduce routing latency)
```

**5. Rolling Updates**

Grove coordinates updates without service disruption:

```
Update Sequence:
1. Start new decode pods (v2) alongside old (v1)
2. Router begins routing new requests to v2
3. Wait for v1 decode pods to finish in-flight requests
4. Terminate v1 decode pods
5. Repeat for prefill pods
6. Finally update router
```

### Complete Disaggregated Stack

```
┌─────────────────────────────────────────────────────────────┐
│                  APPLICATION LAYER (LangChain)               │
│                Distributed across multiple services          │
└───────────────────────┬─────────────────────────────────────┘
                        │ HTTP/gRPC
┌───────────────────────▼─────────────────────────────────────┐
│                     ROUTER LAYER                             │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ Request Router (SGLang Router Component)               │ │
│  │  • Load balancing  • KV cache tracking  • QoS         │ │
│  └────────────────────────────────────────────────────────┘ │
└──────────┬──────────────────────────────┬───────────────────┘
           │                              │
    ┌──────▼──────┐              ┌────────▼────────┐
    │   PREFILL   │              │     DECODE      │
    │    NODES    │──── KV ─────▶│     NODES       │
    └──────┬──────┘    cache     └────────┬────────┘
           │      transfer via            │
           │         NIXL                 │
    ┌──────▼──────────────────────────────▼────────┐
    │         NVIDIA Dynamo + GPU Layer            │
    │    Optimization applied per node type        │
    └──────────────────────────────────────────────┘
           │
    ┌──────▼──────────────────────────────────────┐
    │    Grove Orchestration (Kubernetes Layer)    │
    │  • Gang scheduling    • Health monitoring   │
    │  • Pod placement      • Rolling updates     │
    └──────────────────────────────────────────────┘
```

### Advantages of Disaggregated Architecture

**1. Resource Optimization**
- Prefill nodes: High-memory GPUs, aggressive batching
- Decode nodes: Standard GPUs, optimized for streaming
- Router nodes: CPU-only, cost-effective
- **Result**: 40-60% cost reduction vs. uniform deployment

**2. Independent Scaling**
- Scale prefill for long-context workloads
- Scale decode for high concurrency
- Scale router for request volume
- **Result**: Right-sized capacity for workload

**3. Fault Isolation**
- Prefill failure doesn't affect decode
- Can drain nodes without service disruption
- Rolling updates with zero downtime
- **Result**: 99.9% availability vs. 99% for monolithic

**4. Performance Specialization**
- Prefill optimized for throughput
- Decode optimized for latency
- Router optimized for connection handling
- **Result**: 2-3x improvement in tail latency

### Trade-offs and Considerations

**Benefits:**
- Better resource utilization
- Independent scaling of components
- Fault isolation and resilience
- Specialized optimization per role

**Costs:**
- Increased system complexity
- Network transfer overhead (KV cache movement)
- Additional coordination requirements
- Higher operational burden

**When to Use Disaggregation:**
- ✅ High request volume (>100 QPS)
- ✅ Variable workload patterns
- ✅ Large models requiring multiple GPUs
- ✅ Cost optimization priority
- ❌ Very low latency requirements (<50ms)
- ❌ Small-scale deployments (<10 QPS)
- ❌ Simple operational requirements

---

## Component Integration

### Integration Points

#### LangChain ↔ SGLang Interface

**Communication Pattern**: Request/Response API

**Integration Mechanisms:**

1. **Prompt Construction**:
   - LangChain formats prompts with templates and context
   - Structured output schemas defined in LangChain
   - Passed to SGLang as generation constraints

2. **Request Submission**:
   - LangChain sends formatted prompts to SGLang API
   - Includes parameters: temperature, max tokens, stop sequences
   - Can specify streaming vs batch mode

3. **Response Processing**:
   - SGLang returns generated text (optionally streamed)
   - LangChain output parsers validate and structure response
   - Errors trigger retry logic or fallback strategies

**Key Integration Benefits:**
- LangChain handles application complexity
- SGLang handles inference efficiency
- Clear separation of concerns

#### SGLang ↔ NVIDIA Dynamo Interface

**Communication Pattern**: Computational Graph Execution

**Integration Mechanisms:**

1. **Graph Capture**:
   - SGLang executes model forward pass
   - Dynamo intercepts operations and builds graph representation
   - Graph includes attention, FFN, normalization operations

2. **Optimization Application**:
   - Dynamo analyzes graph for fusion opportunities
   - Applies TensorRT optimizations where beneficial
   - Generates optimized CUDA kernels

3. **Execution Coordination**:
   - SGLang manages request batching and scheduling
   - Dynamo ensures optimal kernel selection per batch size
   - Memory allocation coordinated between layers

**Key Integration Benefits:**
- SGLang focuses on batching and caching logic
- Dynamo focuses on hardware optimization
- Automatic optimization without manual tuning

### Cross-Layer Communication

**Vertical Information Flow:**

```
Application Layer (LangChain):
  Input: User request + context
  Output: Formatted prompt + constraints
         ↓
Inference Layer (SGLang):
  Input: Prompt + generation params
  Output: Token stream
         ↓
Optimization Layer (Dynamo):
  Input: Compute graph
  Output: Optimized kernel execution
```

---

## Data Flow Patterns

### Request Processing Flow

**End-to-End Journey of a Single Request:**

```
1. USER REQUEST
   "What were the key findings in the 2023 climate report?"
          ↓
2. LANGCHAIN (Application Layer)
   - Query understanding and transformation
   - Vector database retrieval (top-k documents)
   - Prompt construction with retrieved context
   - Output schema specification (JSON)
          ↓
3. SGLANG (Inference Layer)
   - Check RadixAttention cache for prefix match
   - Batch with concurrent requests (if any)
   - Execute model forward pass
   - Apply JSON schema constraints during generation
   - Stream tokens as generated
          ↓
4. NVIDIA DYNAMO (Optimization Layer)
   - Fuse attention + constraint operations
   - Optimize memory layout for batch
   - Select TensorRT kernels for GPU
   - Pipeline memory transfers
          ↓
5. GPU EXECUTION
   - Execute optimized kernels
   - Generate tokens
   - Update KV cache
          ↓
6. RESPONSE PROPAGATION (Upward)
   - Dynamo: Efficient kernel completion
   - SGLang: KV cache update, token streaming
   - LangChain: Parse JSON, validate schema, format response
          ↓
7. USER RECEIVES
   Structured JSON response with findings
```

### Data Flow Characteristics

**Downward Flow (Request)**:
- Each layer adds its optimizations
- Information becomes more hardware-specific
- Abstractions progressively lowered

**Upward Flow (Response)**:
- Results propagate back through stack
- Each layer processes and enhances
- Abstractions progressively raised

---

## Optimization Synergy

### 1. Memory Management Coordination

**Problem**: Efficient memory usage across layers

**SGLang Contribution**:
- RadixAttention maintains radix tree of KV cache prefixes
- Multiple requests share common prompt prefixes
- Automatic deduplication without manual configuration

**NVIDIA Dynamo Enhancement**:
- Optimizes memory allocation patterns for radix tree structure
- Fuses cache lookup operations with attention computation
- Minimizes GPU memory transfers between cache and compute units

**Result**: 2-3x memory efficiency improvement for workloads with shared prompt prefixes (common in LangChain RAG applications)

**Example**:
```
Without Coordination:
- 100 requests × 4GB each = 400GB total memory

With SGLang + Dynamo:
- Shared prefix: 3GB (once)
- Unique portions: 100 × 1GB = 100GB
- Total: 103GB (3.9x improvement)
```

### 2. Batching Enhancement

**Problem**: Maximize throughput while maintaining latency

**SGLang Contribution**:
- Continuous batching: dynamically groups requests
- Balances throughput and latency targets
- Requests can enter/exit batch between token generations

**NVIDIA Dynamo Enhancement**:
- Creates specialized kernels for different batch sizes
- Optimizes attention patterns for heterogeneous sequence lengths
- Balances compute and memory bandwidth utilization

**LangChain Integration**:
- Multiple chains or agents execute concurrently
- SGLang batches their LLM calls automatically
- Dynamo ensures optimal kernel selection

**Result**: 6.5x throughput improvement over baseline

### 3. Structured Generation Acceleration

**Problem**: Enforce output constraints efficiently

**SGLang Contribution**:
- Native structured output support
- Enforces JSON schemas, regex patterns during generation
- Integrated into token sampling process

**NVIDIA Dynamo Enhancement**:
- Fuses constraint checking with token sampling operations
- Optimizes lookahead mechanisms for grammar-based generation
- Reduces overhead of constraint validation

**LangChain Application**:
- Output parsers receive guaranteed-valid structured responses
- No retry loops or post-processing needed
- 3-5x faster than generate-then-validate approaches

### Combined Effect

**Individual Benefits**:
- SGLang alone: 3-4x improvement over baseline
- Dynamo alone: 2-3x improvement over baseline

**Synergistic Benefits**:
- Combined: 6-8x improvement over baseline
- Effect is multiplicative, not merely additive
- Each layer enhances the others

---

## Request Flow Examples

### Example 1: Simple RAG Query

**Scenario**: User asks question about company documentation

**Flow**:

```
Step 1: LangChain (Orchestration)
├─ Embed user query: "What is the return policy?"
├─ Search vector DB: retrieve top 3 documents
├─ Construct prompt:
│   "System: You are a helpful assistant.
│    Context: [3 retrieved documents]
│    Question: What is the return policy?
│    Answer in JSON: {policy: string, duration_days: number}"
└─ Send to SGLang

Step 2: SGLang (Inference)
├─ Check RadixAttention cache
│   ├─ System prompt: CACHE HIT (shared with 50 other requests)
│   ├─ Context docs: CACHE HIT (40% match from recent queries)
│   └─ Question: CACHE MISS (unique)
├─ Batch with 3 concurrent requests
├─ Execute model forward pass (only unique portions computed)
└─ Apply JSON schema constraint during generation

Step 3: NVIDIA Dynamo (Optimization)
├─ Fuse attention + schema validation operations
├─ Select optimal batch-4 kernel
├─ Pipeline memory transfers
└─ Execute on GPU

Step 4: Response
├─ JSON generated: {"policy": "30-day returns", "duration_days": 30}
├─ LangChain validates against schema
└─ Return to user

Performance:
- Time: 150ms (vs 800ms without optimization)
- Memory: Reused 70% from cache
```

### Example 2: Multi-Agent Coordination

**Scenario**: Customer service system with 3 specialized agents

**Flow**:

```
Step 1: LangChain (Agent Orchestration)
├─ Routing Agent: Classifies user intent
├─ Technical Agent: If technical issue detected
└─ Billing Agent: If billing question detected

Step 2: SGLang (Batched Inference)
├─ All 3 agents share same LLM instance
├─ System prompts: CACHE HIT (all agents share base prompt)
├─ Agent-specific instructions: CACHE HIT (used frequently)
├─ Batch all 3 agent calls into single forward pass
└─ Generate responses simultaneously

Step 3: NVIDIA Dynamo (Optimization)
├─ Optimize for batch-3 execution
├─ Fuse operations across all agents
└─ Memory sharing across agent contexts

Performance:
- Sequential execution: 600ms (3 × 200ms)
- Batched with optimization: 220ms (2.7x faster)
- Memory shared across agents: 60% reduction
```

### Example 3: Multi-Turn Conversation

**Scenario**: Ongoing customer support conversation

**Flow**:

```
Turn 1: User: "I need help with my order"
├─ LangChain: Store in conversation memory
├─ SGLang: Process, store KV cache
└─ Response: "I'll help. What's your order number?"

Turn 2: User: "Order #12345"
├─ LangChain: Retrieve conversation history
├─ SGLang: RadixAttention finds previous turn's KV cache
│   └─ Reuse 80% of cached context
├─ Dynamo: Optimize incremental generation
└─ Response: "Found order #12345. What issue?"

Turn 3-10: Continued conversation...
├─ Each turn reuses growing conversation context
├─ Memory efficiency improves with conversation length
└─ Incremental cost decreases per turn

Performance Benefits:
- Turn 1: 200ms (baseline)
- Turn 2: 120ms (40% faster - context reuse)
- Turn 10: 90ms (55% faster - extensive reuse)
```

---

## Summary

**Key Architectural Insights:**

1. **Layered Design Enables Specialization**: Each layer focuses on its core competency while leveraging others

2. **Integration Points Are Well-Defined**: Clear APIs between layers enable independent optimization

3. **Data Flow Is Bidirectional**: Requests flow down (abstracting), responses flow up (concretizing)

4. **Synergistic Optimization**: Combined benefits exceed sum of individual optimizations (6-8x vs 2-4x)

5. **Automatic Coordination**: Layers coordinate without manual intervention or configuration

**Practical Implications:**

- **For Developers**: Focus on application logic (LangChain), let lower layers handle optimization
- **For Operators**: Monitor each layer independently, optimize based on bottlenecks
- **For Architects**: Design for the stack—leverage RadixAttention, plan for batching

**Next Steps:**
- For performance analysis, see [Document 3: Performance and Benchmarks](03-performance-benchmarks.md)
- For technical internals, see [Document 4: Technical Deep Dive](04-technical-deep-dive.md)
- For implementation guidance, see [Document 5: Use Cases and Best Practices](05-use-cases-best-practices.md)

---

*Document Version: 1.0*
*Last Updated: January 2025*
*Part of: SGLang-and-Dynamo-example Documentation Suite*
