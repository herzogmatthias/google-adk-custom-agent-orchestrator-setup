import asyncio
import logging
import os
from typing import AsyncGenerator, Dict, Optional, Any

from dotenv import load_dotenv

# --- ADK & GENAI IMPORTS ---
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.models.lite_llm import LiteLlm

# We use types alias 'gt' for clarity
from google.adk.tools import ToolContext
from google.genai import types as gt

# Setup
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- 2. DEFINE DUMMY TOOLS (Schema Only) ---
# The Brain sees these, but we intercept them.
def delegate_research(topic: str) -> str: return "dummy"
def delegate_writing(raw_data: str) -> str: return "dummy"

model_config = LiteLlm(model="gpt-4o-mini")

# Researcher writes to state["researcher_result"]
researcher = LlmAgent(
    name="researcher",
    model=model_config,
    include_contents='none',
    output_key="researcher_result",   # <-- auto-save final text here
    instruction=(
        "You are a Research Specialist.\n"
        "Your current task is:\n"
        "{task}\n\n"                  # <-- injected from session.state["task"]
        "Produce a concise factual report:\n"
        "- 3–7 bullet points of key facts\n"
        "- Then a short explanation paragraph.\n"
        "Do NOT address the user directly; this is an internal report.\n"
    ),
)

def read_state_value(key: str, tool_context: ToolContext) -> Dict[str, Any]:
    """
    Read a single state key and return it to the Orchestrator.

    The value is returned under 'value', and a flag 'exists' indicates
    whether the key was present.
    """
    state = tool_context.state
    exists = key in state
    value = state.get(key)
    return {"key": key, "exists": exists, "value": value}

# Writer writes to state["writer_result"]
writer = LlmAgent(
    name="writer",
    model=model_config,
    include_contents='none',
    output_key="writer_result",       # <-- auto-save final text here
    instruction=(
        "You are a Writing Specialist.\n"
        "Task:\n{task}\n\n"           # <-- state["task"]
        "Latest research report:\n{researcher_result}\n\n"
        "Using the research above, write a polished draft for the user.\n"
        "- Make it clear and well structured.\n"
        "- If the research seems incomplete or contradictory, clearly\n"
        "  explain the problems in your draft so the Orchestrator can react.\n"
        "You are reporting to an Orchestrator, not directly to the user.\n"
    ),
)

# B. THE BRAIN (The Logic)
orchestrator = LlmAgent(
    name="orchestrator",
    model=model_config,
    tools=[read_state_value,  # <-- new
           # still your delegation tools:
           delegate_research,
           delegate_writing],
    instruction=(
        "You are the Orchestrator and the ONLY agent that talks to the user.\n\n"
        "You have these tools:\n"
        "- delegate_research(topic): ask the Researcher to update `researcher_result.\n"
        "- delegate_writing(raw_data): ask the Writer to update `writer_result`.\n"
        "- read_state_value(key): inspect any session.state value.\n\n"
        "State keys you can expect:\n"
        "- task: the current user task or refined task.\n"
        "- researcher_result: last research report.\n"
        "- writer_result: last drafted text.\n\n"
        "Typical flow:\n"
        "1) Talk with the user to clarify the task. Update or refine the task "
        "   description in your own words when you call the researchers/writers.\n"
        "2) When you need background, call delegate_research. On the NEXT turn, "
        "   `researcher_result` will contain the updated report.\n"
        "3) When you want a draft, call delegate_writing with instructions and "
        "   source data (often using `researcher_result` and `task`). "
        "   On the NEXT turn, `writer_result` will contain the new draft.\n"
        "4) You may call read_state_value(key) if you need to inspect arbitrary "
        "   state keys beyond those templated into your prompt.\n"
        "5) Based on research and drafts, either:\n"
        "   - Ask the user a question,\n"
        "   - Call researchers again (if writer/report flagged gaps),\n"
        "   - Call writer again for refinement,\n"
        "   - Or present a final answer to the user.\n"
        "Never mention tools or state keys explicitly to the user.\n"
    ),
)

# --- 4. THE MANAGER (Custom Implementation) ---

class ManagerAgent(BaseAgent):
    
    orchestrator: LlmAgent
    researcher: LlmAgent
    writer: LlmAgent
    
    def __init__(self, orchestrator: LlmAgent, researcher: LlmAgent, writer: LlmAgent):
        super().__init__(name="manager",
                         orchestrator=orchestrator,
                            researcher=researcher,
                            writer=writer,
                         sub_agents=[orchestrator, researcher, writer])


    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        managed_tools = {"delegate_research", "delegate_writing"}
        keep_looping = True

        while keep_looping and not ctx.end_invocation:
            tool_call = None

            # ---------- STEP 1: run orchestrator (user-facing) ----------
            agen = self.orchestrator.run_async(ctx)
            try:
                async for event in agen:
                    yield event
                    function_calls = event.get_function_calls()

                    if function_calls:
                        # Check if *any* of the function calls is one we manage
                        chosen: Optional[Any] = None
                        for fc in function_calls:
                            if fc.name in managed_tools:
                                chosen = fc
                                break

                        if chosen is not None:
                            # Intercept ONLY our own tools
                            tool_call = chosen
                            # Do NOT yield this event, so the user doesn’t see raw tool JSON
                            break

                        # Otherwise, this is e.g. read_state_value; let ADK handle it
                        # normally by just streaming the event and continuing.
                        
                        continue


                    if event.is_final_response():
                        keep_looping = False
                        break
            finally:
                await agen.aclose()

            # If orchestrator didn't call one of *our* tools, loop is done
            if not tool_call:
                break

            # ---------- STEP 2: dispatch worker ----------
            tool_name = tool_call.name
            args = tool_call.args or {}

            payload = args.get("topic") or args.get("raw_data") or ""
            ctx.session.state["task"] = payload  # used for {task} templating

            if tool_name == "delegate_research":
                worker = self.researcher
            elif tool_name == "delegate_writing":
                worker = self.writer
            else:
                # Shouldn't happen because we filtered, but be defensive
                keep_looping = False
                break

            # Run worker: stream to user + capture text for tool response
            worker_chunks: list[str] = []
            worker_gen = worker.run_async(ctx)

            async for w_event in worker_gen:
                # stream worker output to UI
                yield w_event

                    

            worker_output = "\n".join(worker_chunks).strip() or "Worker completed successfully."

            # ---------- STEP 3: synthetic FunctionResponse for this tool call ----------
            function_response = gt.FunctionResponse(
                id=tool_call.id,         # IMPORTANT: same id as the function call
                name=tool_name,
                response={"result": worker_output},
            )

            tool_content = gt.Content(
                role="tool",
                parts=[gt.Part(function_response=function_response)],
            )

            synthetic_event = Event(
                author=self.orchestrator.name,  # orchestrator is the caller
                content=tool_content,
            )

            await ctx.session_service.append_event(
                session=ctx.session,
                event=synthetic_event,
            )
            
            
            
            
root_agent = ManagerAgent(
    orchestrator=orchestrator,
    researcher=researcher,
    writer=writer,
)