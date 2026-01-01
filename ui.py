import streamlit as st
import os
import contextlib
import json
import time
import threading
from dotenv import load_dotenv

# Strands & MCP Imports
from strands import Agent
from strands.tools.mcp import MCPClient
from strands.models.openai import OpenAIModel
from mcp.client.streamable_http import streamablehttp_client

# Hooks
from strands.hooks import HookProvider, HookRegistry
from strands.hooks.events import BeforeToolCallEvent, AfterToolCallEvent

# Streamlit Context Helpers (Required for background threads)
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

# --- 1. UI Configuration & CSS ---
st.set_page_config(
    page_title="MCP Super Agent",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for chat interface
st.markdown("""
<style>
    /* Hide default streamlit chat styling for custom design */
    .stChatMessage {
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    
    /* Tool call badge styling */
    .tool-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 4px 4px 4px 0;
        cursor: pointer;
        transition: transform 0.2s;
    }
    .tool-badge:hover {
        transform: scale(1.05);
    }
    
    /* Tool details card */
    .tool-detail-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 12px;
        border-radius: 8px;
        margin-top: 8px;
        font-size: 0.9rem;
    }
    
    .tool-detail-header {
        font-weight: 700;
        color: #667eea;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    
    .tool-detail-section {
        margin-top: 10px;
        padding: 8px;
        background: white;
        border-radius: 6px;
    }
    
    .tool-detail-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    
    .tool-result-success {
        background-color: #d4edda;
        color: #155724;
        padding: 8px;
        border-radius: 6px;
        border-left: 3px solid #28a745;
        margin-top: 4px;
    }
    
    .tool-result-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 8px;
        border-radius: 6px;
        border-left: 3px solid #dc3545;
        margin-top: 4px;
    }
    
    /* Status container improvements */
    div[data-testid="stStatusWidget"] {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 12px;
        background-color: #fafafa;
    }
</style>
""", unsafe_allow_html=True)

load_dotenv()

# --- 2. Hook: Streamlit Visualization ---
class StreamlitToolHook(HookProvider):
    """
    A Strands Hook that listens for tool events and stores them in session state.
    """
    def __init__(self, container, message_id):
        self.container = container
        self.message_id = message_id
        self.ctx = get_script_run_ctx()
        
        # Initialize tool calls storage for this message
        if "tool_calls" not in st.session_state:
            st.session_state.tool_calls = {}
        if self.message_id not in st.session_state.tool_calls:
            st.session_state.tool_calls[self.message_id] = []
        
    def _ensure_context(self):
        """Attach streamlit context to the current thread if missing."""
        if self.ctx:
            add_script_run_ctx(threading.current_thread(), self.ctx)

    def register_hooks(self, registry: HookRegistry) -> None:
        registry.add_callback(BeforeToolCallEvent, self.on_tool_start)
        registry.add_callback(AfterToolCallEvent, self.on_tool_end)

    def on_tool_start(self, event: BeforeToolCallEvent) -> None:
        self._ensure_context()
        try:
            tool_use = event.tool_use
            
            if isinstance(tool_use, dict):
                tool_name = tool_use.get("name", "Unknown Tool")
                args = tool_use.get("input", tool_use.get("arguments", tool_use.get("parameters", {})))
            else:
                tool_name = getattr(tool_use, "name", "Unknown Tool")
                args = getattr(tool_use, "input", getattr(tool_use, "arguments", getattr(tool_use, "parameters", {})))

            # Store tool call info
            tool_call_data = {
                "name": tool_name,
                "args": args,
                "timestamp": time.strftime('%H:%M:%S'),
                "result": None,
                "error": False
            }
            
            st.session_state.tool_calls[self.message_id].append(tool_call_data)
            
            # Show in status container
            with self.container:
                st.write(f"🔧 Calling: **{tool_name}**")
                
        except Exception as e:
            with self.container:
                st.warning(f"⚠️ Tool started (Display Error: {e})")

    def on_tool_end(self, event: AfterToolCallEvent) -> None:
        self._ensure_context()
        try:
            # Update the last tool call with results
            if st.session_state.tool_calls[self.message_id]:
                last_tool = st.session_state.tool_calls[self.message_id][-1]
                
                result_obj = event.result
                is_error = getattr(result_obj, 'is_error', False)
                
                content = result_obj
                if hasattr(result_obj, 'content'):
                    content = result_obj.content
                elif isinstance(result_obj, dict) and 'content' in result_obj:
                    content = result_obj['content']

                # Extract text summary
                text_summary = None
                if isinstance(content, list):
                    texts = []
                    for item in content:
                        val = None
                        if isinstance(item, dict):
                            val = item.get('text')
                        elif hasattr(item, 'text'):
                            val = item.text
                        if val:
                            texts.append(val)
                    if texts:
                        text_summary = "\n".join(texts)
                
                last_tool["result"] = text_summary or str(content)
                last_tool["error"] = is_error
                last_tool["raw_result"] = content
                
        except Exception as e:
            pass

# --- 3. Session State Management ---
if "mcp_registry" not in st.session_state:
    st.session_state.mcp_registry = {}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "tool_calls" not in st.session_state:
    st.session_state.tool_calls = {}

# --- 4. Sidebar: Settings & Presets ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = st.text_input("OpenAI API Key", type="password", help="Required for GPT-4")
        if not api_key:
            st.warning("⚠️ API Key missing")
    
    st.divider()

    # Temperature Control
    st.subheader("🌡️ Model Settings")
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness. Lower = more focused, Higher = more creative"
    )
    
    st.divider()

    # System Prompt
    st.subheader("📝 System Prompt")
    system_prompt = st.text_area(
        "Edit System Prompt",
        value="You are a helpful assistant. Use available tools to answer questions clearly and accurately.",
        height=150,
        help="Define how the agent should behave"
    )
    
    st.divider()
    
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.tool_calls = {}
        st.toast("Conversation cleared!", icon="🧹")
        st.rerun()

# --- 5. Main Content ---
st.title("🧬 Strands Agent")
st.caption("Multi-MCP Connected Assistant")

# Tabs
tab_chat, tab_tools, tab_settings = st.tabs(["💬 Chat", "🧰 Tool Explorer", "🔌 Connections"])

# --- TAB: Connections ---
with tab_settings:
    st.subheader("🔗 Connect MCP Servers")
    col1, col2 = st.columns([3, 1])
    with col1:
        new_url = st.text_input("Server URL", value="http://localhost:8000/mcp", placeholder="http://...")
    with col2:
        st.write("") 
        st.write("") 
        if st.button("Connect", use_container_width=True):
            if new_url:
                with st.spinner(f"Handshaking with {new_url}..."):
                    try:
                        client = MCPClient(lambda: streamablehttp_client(url=new_url))
                        with client:
                            tools = client.list_tools_sync()
                            tool_meta = [{
                                "name": getattr(t, 'tool_name', 'Unknown'),
                                "desc": getattr(t, 'description', 'No description'),
                                "schema": getattr(t, 'input_schema', {})
                            } for t in tools]
                            
                            st.session_state.mcp_registry[new_url] = tool_meta
                        st.toast(f"Connected! Found {len(tools)} tools.", icon="✅")
                        time.sleep(1)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Connection Failed: {e}")

    # Active Connections List
    if st.session_state.mcp_registry:
        st.markdown("### Active Connections")
        for url, tools in list(st.session_state.mcp_registry.items()):
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(f"**🟢 {url}**")
                c1.caption(f"{len(tools)} tools available")
                if c2.button("Disconnect", key=url):
                    del st.session_state.mcp_registry[url]
                    st.rerun()
    else:
        st.info("No active connections. Add a server above.")

# --- TAB: Tool Explorer ---
with tab_tools:
    st.subheader("🔍 Available Tools")
    if not st.session_state.mcp_registry:
        st.warning("Connect an MCP server to see tools.")
    else:
        for url, tools in st.session_state.mcp_registry.items():
            st.markdown(f"#### From: `{url}`")
            for t in tools:
                with st.expander(f"🛠️ **{t['name']}**"):
                    st.write(f"_{t['desc']}_")
                    st.markdown("**Input Schema:**")
                    st.json(t['schema'])

# --- TAB: Chat Interface ---
with tab_chat:
    # Create a container for messages with max height and scrolling
    chat_container = st.container()
    
    with chat_container:
        # 1. Render History
        if not st.session_state.messages:
            st.markdown(
                """
                <div style="text-align: center; color: #666; margin-top: 50px;">
                    <h3>👋 Ready to Chat!</h3>
                    <p>Connect your MCP servers and ask questions below.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )

        for idx, msg in enumerate(st.session_state.messages):
            message_id = f"msg_{idx}"
            
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                # Show tool badges if this message has tool calls
                if message_id in st.session_state.tool_calls and st.session_state.tool_calls[message_id]:
                    tool_calls = st.session_state.tool_calls[message_id]
                    
                    # Display tool badges
                    cols = st.columns(len(tool_calls))
                    for i, tool in enumerate(tool_calls):
                        with cols[i]:
                            # Create expandable section for each tool
                            with st.expander(f"🔧 {tool['name']}", expanded=False):
                                st.markdown(f"<div class='tool-detail-header'>⏰ {tool['timestamp']}</div>", unsafe_allow_html=True)
                                
                                # Parameters
                                if tool['args']:
                                    st.markdown("<div class='tool-detail-label'>📥 Parameters</div>", unsafe_allow_html=True)
                                    st.json(tool['args'], expanded=False)
                                
                                # Result
                                st.markdown("<div class='tool-detail-label'>📤 Result</div>", unsafe_allow_html=True)
                                if tool['error']:
                                    st.markdown(f"<div class='tool-result-error'>❌ {tool['result']}</div>", unsafe_allow_html=True)
                                else:
                                    st.markdown(f"<div class='tool-result-success'>✅ {tool['result']}</div>", unsafe_allow_html=True)
                                
                                # Show raw data option with toggle
                                if 'raw_result' in tool:
                                    if st.checkbox("View Raw Data", key=f"raw_{message_id}_{i}"):
                                        st.json(tool['raw_result'])

    # 2. Handle Input (Fixed at bottom)
    if user_input := st.chat_input("Ask a question (e.g., 'Check weather in London')..."):
        if not api_key:
            st.error("Please enter an API Key in the sidebar.")
            st.stop()
            
        # Add to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Create message ID for this assistant response
        message_id = f"msg_{len(st.session_state.messages)}"
        
        # Rerun to show user message immediately
        st.rerun()

    # 3. Agent Execution (only if last message is from user)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        message_id = f"msg_{len(st.session_state.messages)}"
        
        with st.chat_message("assistant"):
            status_box = st.status("🧠 Thinking & Processing...", expanded=True)
            response_placeholder = st.empty()
            
            try:
                with contextlib.ExitStack() as stack:
                    active_tools = []
                    
                    # Only connect to MCP servers if any are registered
                    if st.session_state.mcp_registry:
                        for url in st.session_state.mcp_registry.keys():
                            try:
                                client = MCPClient(lambda u=url: streamablehttp_client(url=u))
                                stack.enter_context(client)
                                server_tools = client.list_tools_sync()
                                active_tools.extend(server_tools)
                            except Exception as e:
                                status_box.warning(f"⚠️ Lost connection to {url}")

                        if active_tools:
                            status_box.write(f"✅ Connected to {len(active_tools)} tools.")
                    else:
                        status_box.write("ℹ️ No MCP tools connected. Running without tools.")

                    model = OpenAIModel(
                        model_id="gpt-4o",
                        client_args={"api_key": api_key},
                        params={"temperature": temperature, "max_tokens": 1000}
                    )

                    history_text = "\n".join(
                        [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-5:]]
                    )
                    full_prompt = (
                        f"HISTORY:\n{history_text}\n\n"
                        f"USER REQUEST: {st.session_state.messages[-1]['content']}"
                    )

                    agent = Agent(
                        model=model,
                        tools=active_tools if active_tools else [],
                        system_prompt=system_prompt,
                        hooks=[StreamlitToolHook(status_box, message_id)] if active_tools else []
                    )
                    
                    response = agent(full_prompt)
                    
                    status_box.update(label="✅ Finished Processing", state="complete", expanded=False)
                    response_placeholder.markdown(response)
                    
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Rerun to show tool badges
                    st.rerun()

            except Exception as e:
                status_box.update(label="❌ Error", state="error")
                st.error(f"An error occurred: {e}")