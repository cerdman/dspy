# Building Memory-Enabled Agents with DSPy ReAct and Hindsight

This tutorial demonstrates how to build intelligent conversational agents that can remember information across interactions using DSPy's ReAct framework combined with [Hindsight](https://github.com/vectorize-io/hindsight)'s memory capabilities. Hindsight offers a unique approach to agent memory that mimics human memory structures (World Facts, Experiences, Opinions, Observations), allowing agents to not just store data but also form insights and learn from experiences.

## What You'll Build

By the end of this tutorial, you'll have a memory-enabled agent that can:

- **Retain information** about users and conversations as facts or experiences
- **Recall relevant memories** using Hindsight's advanced retrieval strategies
- **Reflect on past interactions** to generate new insights and observations
- **Provide personalized responses** based on long-term context

## Prerequisites

- Basic understanding of DSPy and ReAct agents
- Python 3.10+ installed
- A running Hindsight server (see below)
- API keys for your preferred LLM provider (e.g., OpenAI)

## Installation and Setup

First, install the necessary Python packages:

```bash
pip install dspy hindsight-client
```

### Setting up Hindsight

Hindsight is best run via Docker. Ensure you have Docker installed and run the following command to start a local Hindsight instance:

```bash
export OPENAI_API_KEY=your-openai-api-key

docker run --rm -it --pull always -p 8888:8888 -p 9999:9999 \
  -e HINDSIGHT_API_LLM_API_KEY=$OPENAI_API_KEY \
  -e HINDSIGHT_API_LLM_MODEL=gpt-4o \
  -v $HOME/.hindsight-docker:/home/hindsight/.pg0 \
  ghcr.io/vectorize-io/hindsight:latest
```

This will start the Hindsight API on `http://localhost:8888` and the UI on `http://localhost:9999`.

## Step 1: Understanding Hindsight Integration

Hindsight provides three main operations for interacting with memory:

1.  **Retain**: Store new information. Hindsight automatically processes this into facts or experiences.
2.  **Recall**: Retrieve relevant memories based on a query.
3.  **Reflect**: Analyze existing memories to form higher-level observations and opinions.

Let's initialize the Hindsight client and configure DSPy:

```python
import dspy
from hindsight_client import Hindsight
import os
from datetime import datetime

# Configure DSPy
lm = dspy.LM(model='openai/gpt-4o-mini', api_key=os.environ.get("OPENAI_API_KEY"))
dspy.configure(lm=lm)

# Initialize Hindsight client
# Assumes Hindsight is running locally on port 8888
client = Hindsight(base_url="http://localhost:8888")
```

## Step 2: Create Memory-Aware Tools

We'll create a wrapper class `HindsightTools` that exposes Hindsight's capabilities as tools for our ReAct agent.

```python
class HindsightTools:
    """Tools for interacting with the Hindsight memory system."""

    def __init__(self, client: Hindsight, bank_id: str = "default"):
        self.client = client
        self.bank_id = bank_id

    def retain_memory(self, content: str, context: str = "conversation") -> str:
        """
        Store information in memory.

        Args:
            content: The information to remember.
            context: Optional context about the information (e.g., "user_preference", "conversation").
        """
        try:
            self.client.retain(
                bank_id=self.bank_id,
                content=content,
                context=context
            )
            return f"Successfully retained memory: {content}"
        except Exception as e:
            return f"Error retaining memory: {str(e)}"

    def recall_memories(self, query: str) -> str:
        """
        Search for relevant memories.

        Args:
            query: The question or topic to search for in memory.
        """
        try:
            results = self.client.recall(bank_id=self.bank_id, query=query)

            if not results:
                return "No relevant memories found."

            # Hindsight returns a list of result objects.
            # We'll format them for the agent.
            memory_text = "Relevant memories found:\n"
            for i, result in enumerate(results):
                # Adjust attribute access based on actual response structure
                # Typically results have 'content' or similar fields
                # Here we assume a string representation or 'content' attribute is available
                content = getattr(result, 'content', str(result))
                memory_text += f"{i+1}. {content}\n"

            return memory_text
        except Exception as e:
            return f"Error recalling memories: {str(e)}"

    def reflect_on_memories(self, topic: str) -> str:
        """
        Reflect on existing memories to generate insights.

        Args:
            topic: The topic or question to reflect upon.
        """
        try:
            # The reflect operation returns a generated insight
            insight = self.client.reflect(bank_id=self.bank_id, query=topic)
            return f"Reflection insight: {insight}"
        except Exception as e:
            return f"Error reflecting on memories: {str(e)}"

def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
```

## Step 3: Build the Memory-Enhanced ReAct Agent

Now we define the agent signature and the module itself. The agent will have access to the Hindsight tools to manage its memory.

```python
class MemoryQA(dspy.Signature):
    """
    You are a helpful assistant with access to a long-term memory system (Hindsight).
    When the user provides new personal information or facts, use 'retain_memory' to store them.
    When answering questions, use 'recall_memories' to check if you have relevant information.
    If you need to analyze patterns or form opinions about the user or topics, use 'reflect_on_memories'.
    """
    user_input: str = dspy.InputField()
    response: str = dspy.OutputField()

class HindsightReActAgent(dspy.Module):
    """A ReAct agent enhanced with Hindsight memory capabilities."""

    def __init__(self, client: Hindsight, bank_id: str = "default"):
        super().__init__()
        self.memory_tools = HindsightTools(client, bank_id)

        # Create tools list for ReAct
        self.tools = [
            self.memory_tools.retain_memory,
            self.memory_tools.recall_memories,
            self.memory_tools.reflect_on_memories,
            get_current_time
        ]

        # Initialize ReAct with our tools
        self.react = dspy.ReAct(
            signature=MemoryQA,
            tools=self.tools,
            max_iters=6
        )

    def forward(self, user_input: str):
        """Process user input with memory-aware reasoning."""
        return self.react(user_input=user_input)
```

## Step 4: Running the Agent

Let's put it all together in a demonstration script. We will simulate a conversation where the user introduces themselves, and then asks the agent to recall that information later.

```python
import time

def run_hindsight_agent_demo():
    """Demonstration of Hindsight-enhanced ReAct agent."""

    # Initialize Hindsight client
    # Make sure your Hindsight server is running!
    client = Hindsight(base_url="http://localhost:8888")

    # Use a specific bank for this demo
    bank_id = "user_alice_demo"

    # Create our agent
    agent = HindsightReActAgent(client, bank_id=bank_id)

    print(f"🧠 Hindsight Memory Agent Demo (Bank: {bank_id})")
    print("=" * 50)

    conversations = [
        "Hi, I'm Alice. I work as a software engineer at Google.",
        "I recently started learning to play the guitar.",
        "What do you know about my career?",
        "I'm finding it hard to practice guitar every day because of work.",
        "Reflect on my work-life balance based on what I've told you.",
        "What should I focus on?"
    ]

    for i, user_input in enumerate(conversations, 1):
        print(f"\n📝 User: {user_input}")

        try:
            response = agent(user_input=user_input)
            print(f"🤖 Agent: {response.response}")

            # Small delay to allow Hindsight to process async tasks if any
            time.sleep(1)

        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Ensure OPENAI_API_KEY is set for DSPy configuration in Step 1
    if not os.environ.get("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY environment variable.")
    else:
        run_hindsight_agent_demo()
```

## Expected Output

When running the demo, you should see the agent interacting with the Hindsight tools.

1.  **Retention**: When Alice introduces herself, the agent calls `retain_memory` to store her name and job.
2.  **Recall**: When asked about her career, the agent calls `recall_memories` with a query like "Alice career" or "Alice job" and uses the retrieved info to answer.
3.  **Reflection**: When asked to reflect, the agent calls `reflect_on_memories`. Hindsight might generate an observation like "Alice is a software engineer who is struggling to balance her new hobby (guitar) with her work responsibilities."

## Next Steps

- **Explore Hindsight UI**: Check `http://localhost:9999` to visualize the memories (facts, experiences) created during the conversation.
- **Persistent Memory**: Unlike simple vector stores, Hindsight evolves its understanding. Try having longer conversations across multiple sessions.
- **Multi-User Support**: Use different `bank_id`s for different users to maintain separate memory contexts.

This integration allows your DSPy agents to have a "human-like" memory that improves over time, reducing hallucinations and improving context retention in long-running applications.
