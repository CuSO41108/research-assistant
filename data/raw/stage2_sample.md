# Stage 2 Sample Notes

Stage 2 focuses on tool use, retrieval augmented generation, and memory.

The harness controls the agent loop, maximum steps, tool execution, failure
handling, and trace records.

Short-term memory keeps recent conversation messages. Session memory can store a
compressed summary. Long-term memory stores durable facts, preferences, and
project knowledge.

Retrieved chunks should be added to the context with citations so the assistant
can answer from evidence instead of guessing.

