import os
from dotenv import load_dotenv
from strands import Agent
from strands.tools.mcp import MCPClient
from strands.models.openai import OpenAIModel
from mcp.client.streamable_http import streamablehttp_client

# 1. Load Env
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment variables")

# 2. Configure Model
model = OpenAIModel(
    model_id="gpt-4o",
    params={"temperature": 0.7, "max_tokens": 1000}
)

# 3. Configure Connection
mcp_client = MCPClient(
    lambda: streamablehttp_client(
        url="http://localhost:8000/mcp", 
    )
)

print("Connecting to MCP server...")

# 4. Open Connection and Start Chat Loop
with mcp_client:
    # Fetch tools once upon connection
    remote_tools = mcp_client.list_tools_sync()
    print(f"Connected! Tools available: {[t.tool_name for t in remote_tools]}")

    # Initialize Agent
    agent = Agent(
        model=model,
        tools=remote_tools,
        system_prompt="You are a helpful assistant. Use the available tools to answer user questions."
    )

    print("\n--- Chat Session Started (Type 'quit' to exit) ---")
    
    # 5. Interactive Loop
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ")
            
            # Check for exit command
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Closing connection. Goodbye!")
                break
            
            # Pass input to agent (Agent maintains history automatically in this session)
            response = agent(user_input)
            
            # Print response
            print(f"Agent: {response}")

        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")