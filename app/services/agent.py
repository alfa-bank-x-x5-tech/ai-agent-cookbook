"""LangGraph agent for chat bot."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from app.config import settings
from app.services.llm_service import LLMService
from app.services.vector_store import VectorStore
from app.utils.prompt_loader import get_prompt_loader


class AgentState(TypedDict):
    """State for the agent."""
    messages: Annotated[list[BaseMessage], add_messages]
    context: str
    sources: list[str]
    iteration: int


class ChatAgent:
    """LangGraph-based chat agent."""

    def __init__(self) -> None:
        """Initialize chat agent."""
        self._graph: StateGraph | None = None
        self._llm_service: LLMService | None = None
        self._vector_store: VectorStore | None = None

    async def __aenter__(self) -> "ChatAgent":
        """Async context manager entry."""
        await self._initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        if self._llm_service:
            await self._llm_service.__aexit__(exc_type, exc_val, exc_tb)
        if self._vector_store:
            await self._vector_store.__aexit__(exc_type, exc_val, exc_tb)

    async def _initialize(self) -> None:
        """Initialize the agent."""
        self._llm_service = LLMService()
        await self._llm_service.__aenter__()

        self._vector_store = VectorStore()
        await self._vector_store.__aenter__()

        # Create the graph
        self._graph = self._create_graph()

    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow."""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("generate", self._generate_response)
        workflow.add_node("reflect", self._reflect_response)

        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_conditional_edges(
            "generate",
            self._should_reflect,
            {
                "reflect": "reflect",
                "end": END,
            }
        )
        workflow.add_edge("reflect", "generate")

        return workflow.compile()

    async def _retrieve_context(self, state: AgentState) -> AgentState:
        """Retrieve relevant context from vector store."""
        if not self._llm_service or not self._vector_store:
            raise RuntimeError("Agent not initialized")

        # Get the last user message
        last_message = state["messages"][-1]
        if isinstance(last_message, HumanMessage):
            query = last_message.content
        else:
            query = str(last_message.content)

        # Generate embedding for the query
        query_embedding = await self._llm_service.generate_single_embedding(query)

        # Search for similar documents
        similar_docs = await self._vector_store.search_similar(
            query_embedding=query_embedding,
            limit=settings.vector_search_limit,
            score_threshold=settings.similarity_threshold,
        )

        # Build context
        context_parts = []
        sources = []

        for doc in similar_docs:
            context_parts.append(doc["content"])
            if doc["source"]:
                sources.append(doc["source"])

        context = "\n\n".join(context_parts)

        return {
            **state,
            "context": context,
            "sources": sources,
        }

    async def _generate_response(self, state: AgentState) -> AgentState:
        """Generate response using LLM."""
        if not self._llm_service:
            raise RuntimeError("Agent not initialized")

        # Create system message with context
        system_content = self._create_system_prompt(state.get("context", ""))
        system_message = self._llm_service.create_system_message(system_content)

        # Prepare messages
        messages = [system_message] + state["messages"]

        # Generate response
        response_content = await self._llm_service.generate_response(messages)
        response_message = self._llm_service.create_ai_message(response_content)

        return {
            **state,
            "messages": state["messages"] + [response_message],
            "iteration": state.get("iteration", 0) + 1,
        }

    async def _reflect_response(self, state: AgentState) -> AgentState:
        """Reflect on the response and potentially improve it."""
        if not self._llm_service:
            raise RuntimeError("Agent not initialized")

        # Create reflection prompt
        reflection_prompt = self._create_reflection_prompt(state)
        reflection_message = self._llm_service.create_human_message(reflection_prompt)

        # Get reflection
        reflection = await self._llm_service.generate_response([reflection_message])

        # If reflection suggests improvement, update the response
        if "improve" in reflection.lower() or "better" in reflection.lower():
            # Generate improved response
            improved_response = await self._llm_service.generate_response(
                state["messages"] + [self._llm_service.create_human_message(reflection)]
            )

            # Replace the last AI message
            new_messages = state["messages"][:-1] + [
                self._llm_service.create_ai_message(improved_response)
            ]

            return {
                **state,
                "messages": new_messages,
            }

        return state

    def _should_reflect(self, state: AgentState) -> str:
        """Determine if we should reflect on the response."""
        iteration = state.get("iteration", 0)

        # Only reflect on first iteration and if we have context
        if iteration == 1 and state.get("context"):
            return "reflect"

        return "end"

    def _create_system_prompt(self, context: str) -> str:
        """Create system prompt with context."""
        prompt_loader = get_prompt_loader()
        base_prompt = prompt_loader.load_prompt("system_prompt")

        if context:
            base_prompt += f"\n\nКонтекст из кукбука:\n{context}"

        return base_prompt

    def _create_reflection_prompt(self, state: AgentState) -> str:
        """Create reflection prompt."""
        last_message = state["messages"][-1]
        context = state.get("context", "")

        prompt_loader = get_prompt_loader()
        return prompt_loader.format_prompt(
            "reflection_prompt",
            response=str(last_message.content),
            context=context,
        )

    async def chat(
        self,
        message: str,
        conversation_history: list[BaseMessage] | None = None,
    ) -> dict[str, Any]:
        """Process a chat message."""
        if not self._graph:
            await self._initialize()

        # Prepare initial state
        messages = conversation_history or []
        if self._llm_service:
            messages.append(self._llm_service.create_human_message(message))

        initial_state = AgentState(
            messages=messages,
            context="",
            sources=[],
            iteration=0,
        )

        # Run the graph
        if not self._graph:
            raise RuntimeError("Agent graph not initialized")

        final_state = await self._graph.ainvoke(initial_state)

        # Extract response
        last_message = final_state["messages"][-1]

        return {
            "response": last_message.content,
            "sources": final_state.get("sources", []),
            "conversation_history": final_state["messages"],
        }
