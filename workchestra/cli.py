from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from workchestra.agents.lead import LeadAgent
from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.demos.coding import (
    CodingDemoResponder,
    coding_demo_plan,
    copy_demo_repository,
)
from workchestra.demos.document import DocumentDemoResponder, document_demo_plan
from workchestra.core.models import MemoryType, RunStatus
from workchestra.conversation import ConversationSession, final_output
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse
from workchestra.llm.openai_compatible import OpenAICompatibleProvider
from workchestra.memory import KeywordMemoryRetriever
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.sandbox import LocalSandbox, SandboxPolicy
from workchestra.service import WorkchestraService, demo_plan
from workchestra.skills import (
    LoadSkillTool,
    SkillEvolutionManager,
    SkillEvolutionReviewer,
    SkillRegistry,
    SkillRuntime,
    SkillVersionStore,
)
from workchestra.tools.local import local_tools
from workchestra.tools.registry import ToolRegistry

app = typer.Typer(
    help="Workchestra multi-agent task execution platform",
    invoke_without_command=True,
    no_args_is_help=False,
)
artifact_app = typer.Typer(help="Inspect persisted artifacts")
skill_app = typer.Typer(help="Inspect progressively loaded skills")
demo_app = typer.Typer(help="Run deterministic end-to-end demos")
memory_app = typer.Typer(help="Manage long-term memory")
instruction_app = typer.Typer(help="Manage personal instructions")
app.add_typer(artifact_app, name="artifact")
app.add_typer(skill_app, name="skill")
app.add_typer(demo_app, name="demo")
app.add_typer(memory_app, name="memory")
app.add_typer(instruction_app, name="instruction")
console = Console()
DEFAULT_DB = Path(".workchestra/workchestra.db")
BUILTIN_SKILLS = Path(__file__).resolve().parent.parent / "skills"
DEMO_REPOSITORY = Path(__file__).resolve().parent.parent / "examples" / "demo_repo"


def _repository() -> SQLiteTaskRepository:
    return SQLiteTaskRepository(DEFAULT_DB)


def _task_table(repository: SQLiteTaskRepository, run_id: str) -> Table:
    table = Table(title=f"Tasks · {run_id}")
    table.add_column("ID")
    table.add_column("Task")
    table.add_column("Agent")
    table.add_column("Status")
    table.add_column("Retries")
    for task in repository.list_tasks(run_id):
        table.add_row(
            task.id, task.title, task.assignee, task.status,
            f"{task.retry_count}/{task.max_retries}",
        )
    return table


def _runtime(
    repository: SQLiteTaskRepository,
    service: WorkchestraService,
    provider,
    profiles,
    *,
    max_iterations: int = 8,
) -> AgentRuntime:
    skill_runtime = SkillRuntime(SkillRegistry.discover(BUILTIN_SKILLS))
    evolution = _skill_evolution(repository, skill_runtime, provider, profiles)
    sandbox = LocalSandbox(SandboxPolicy(
        root=Path.cwd(),
        allowed_commands=["python", "python3", "pytest", "git", "go", "npm"],
        timeout=60,
        max_output_bytes=1_000_000,
    ))
    tools = ToolRegistry(
        [LoadSkillTool(skill_runtime, evolution), *local_tools(sandbox)],
        trace_recorder=repository,
    )
    return AgentRuntime(
        provider,
        profiles,
        tools,
        handoffs=service.artifacts,
        skills=skill_runtime,
        trace_recorder=repository,
        max_iterations=max_iterations,
        memory=KeywordMemoryRetriever(repository),
        instructions=repository,
        skill_evolution=evolution,
    )


def _skill_evolution(repository, skill_runtime, provider, profiles):
    return SkillEvolutionManager(
        repository,
        skill_runtime,
        SkillEvolutionReviewer(provider, profiles),
        version_store=SkillVersionStore(DEFAULT_DB.parent / "skill_evolution"),
    )


def _online_provider(provider: str):
    if provider == "openai":
        return OpenAICompatibleProvider.from_env()
    if provider == "deepseek":
        return OpenAICompatibleProvider.from_deepseek_env()
    raise ValueError("provider must be 'openai' or 'deepseek'")


def _interactive_providers(provider: str):
    if provider == "mock":
        planner = MockLLMProvider(responder=lambda _messages, _tools: LLMResponse(
            content=demo_plan().model_dump_json()
        ))
        worker = MockLLMProvider(responder=lambda messages, _: LLMResponse(
            content=f"Completed: {messages[-1].content.splitlines()[0]}"
        ))
        return planner, worker
    online = _online_provider(provider)
    return online, online


def _chat(provider: str) -> None:
    try:
        planner_provider, worker_provider = _interactive_providers(provider)
    except ValueError as error:
        console.print(f"[red]Configuration error:[/red] {error}")
        raise typer.Exit(code=2) from error

    repository = _repository()
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    lead = LeadAgent(planner_provider, profiles)
    worker = _runtime(repository, service, worker_provider, profiles)
    session = ConversationSession()

    console.print("[bold cyan]Workchestra[/bold cyan]  [dim]multi-agent workspace[/dim]")
    console.print(f"[dim]provider: {provider} · cwd: {Path.cwd()}[/dim]")
    console.print("[dim]输入任务开始对话；/help 查看命令，/exit 退出。[/dim]\n")

    while True:
        try:
            message = console.input("[bold green]›[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            return
        if not message:
            continue
        if message in {"/exit", "/quit"}:
            console.print("[dim]Bye.[/dim]")
            return
        if message == "/help":
            console.print(
                "[bold]/help[/bold] 显示帮助  "
                "[bold]/history[/bold] 查看本轮会话  "
                "[bold]/clear[/bold] 清空上下文  "
                "[bold]/exit[/bold] 退出"
            )
            continue
        if message == "/clear":
            session.clear()
            console.print("[dim]Conversation context cleared.[/dim]")
            continue
        if message == "/history":
            if not session.turns:
                console.print("[dim]No conversation history.[/dim]")
            for index, turn in enumerate(session.turns, 1):
                console.print(
                    f"[dim]{index}.[/dim] {turn.user} "
                    f"[dim]({turn.run_id})[/dim]"
                )
            continue
        if message.startswith("/"):
            console.print("[yellow]Unknown command. Use /help.[/yellow]")
            continue

        objective = session.objective(message)
        created_run: list[str] = []
        console.print("[dim]Planning and executing…[/dim]")
        try:
            run_id, status, _plan = asyncio.run(service.plan_and_execute(
                objective,
                lead,
                worker,
                on_run_created=created_run.append,
            ))
        except KeyboardInterrupt:
            if created_run:
                console.print(
                    "\n[yellow]Execution stopped safely.[/yellow] Resume with: "
                    f"workchestra resume {created_run[0]} --provider {provider}"
                )
            else:
                console.print("\n[yellow]Request cancelled.[/yellow]")
            continue
        except Exception as error:
            console.print(f"[red]Request failed:[/red] {error}")
            continue

        if status is RunStatus.SUCCEEDED:
            answer = final_output(repository, run_id)
            console.print("\n[bold cyan]Workchestra[/bold cyan]")
            console.print(answer, markup=False)
            console.print(f"[dim]run: {run_id}[/dim]\n")
            session.add(message, answer, run_id)
        else:
            console.print(f"[red]Run {run_id} ended with {status}.[/red]")


@app.callback()
def main(
    ctx: typer.Context,
    provider: str = typer.Option(
        "deepseek", "--provider", "-p",
        help="Provider for interactive mode: mock, openai, or deepseek",
    ),
) -> None:
    """Launch interactive mode when no subcommand is supplied."""
    if ctx.invoked_subcommand is None:
        if provider not in {"mock", "openai", "deepseek"}:
            raise typer.BadParameter("must be 'mock', 'openai', or 'deepseek'")
        _chat(provider)


@app.command("chat")
def chat_command(
    provider: str = typer.Option(
        "deepseek", "--provider", "-p",
        help="LLM provider: mock, openai, or deepseek",
    ),
) -> None:
    """Start an interactive multi-turn conversation."""
    if provider not in {"mock", "openai", "deepseek"}:
        raise typer.BadParameter("must be 'mock', 'openai', or 'deepseek'")
    _chat(provider)


@app.command("run")
def run_command(
    task: str = typer.Argument("demo", help="The final objective for LeadAgent"),
    provider: str = typer.Option(
        "mock", "--provider", help="LLM provider: mock, openai, or deepseek"
    ),
) -> None:
    """Plan a task DAG and execute it with shared AgentRuntime workers."""
    repository = _repository()
    service = WorkchestraService(repository)
    profiles = builtin_profiles()

    if provider == "mock":
        planner_provider = MockLLMProvider([demo_plan().model_dump_json()])
        worker_provider = MockLLMProvider(responder=lambda messages, _: LLMResponse(
            content=f"Completed: {messages[-1].content.splitlines()[0]}"
        ))
    elif provider == "openai":
        try:
            online_provider = OpenAICompatibleProvider.from_env()
        except ValueError as error:
            console.print(f"[red]Configuration error:[/red] {error}")
            raise typer.Exit(code=2) from error
        planner_provider = online_provider
        worker_provider = online_provider
    elif provider == "deepseek":
        try:
            online_provider = OpenAICompatibleProvider.from_deepseek_env()
        except ValueError as error:
            console.print(f"[red]Configuration error:[/red] {error}")
            raise typer.Exit(code=2) from error
        planner_provider = online_provider
        worker_provider = online_provider
    else:
        console.print("[red]--provider must be 'mock', 'openai', or 'deepseek'[/red]")
        raise typer.Exit(code=2)

    lead = LeadAgent(planner_provider, profiles)
    worker = _runtime(repository, service, worker_provider, profiles)
    console.print("[bold cyan]Workchestra[/bold cyan]\n\nPlanning…")
    created_run: list[str] = []

    def show_created_run(value: str) -> None:
        created_run.append(value)
        console.print(f"Run: [bold]{value}[/bold]")

    try:
        run_id, status, plan = asyncio.run(
            service.plan_and_execute(
                task,
                lead,
                worker,
                on_run_created=show_created_run,
            )
        )
    except KeyboardInterrupt as error:
        if created_run:
            console.print(
                f"\n[yellow]Execution stopped safely.[/yellow] Resume with: "
                f"workchestra resume {created_run[0]} --provider {provider}"
            )
        raise typer.Exit(code=130) from error
    console.print("[green]✓ DAG validated[/green]")
    console.print(f"LeadAgent created {len(plan.tasks)} tasks.")
    console.print(_task_table(repository, run_id))
    console.print(f"\nRun [bold]{run_id}[/bold]: [bold]{status}[/bold]")
    if status is not RunStatus.SUCCEEDED:
        raise typer.Exit(code=1)


@app.command()
def status(run_id: str) -> None:
    """Show persisted task state for a run."""
    repository = _repository()
    console.print(_task_table(repository, run_id))
    console.print(f"Run status: [bold]{repository.get_run_status(run_id)}[/bold]")
    console.print(
        f"Artifacts: {len(repository.list_artifacts(run_id))} · "
        f"Checkpoints: {len(repository.list_checkpoints(run_id))}"
    )


@app.command()
def resume(
    run_id: str,
    provider: str = typer.Option(
        "mock", "--provider", help="LLM provider: mock, openai, or deepseek"
    ),
) -> None:
    """Resume a persisted run at task granularity."""
    repository = _repository()
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    if provider == "mock":
        worker_provider = MockLLMProvider(responder=lambda messages, _: LLMResponse(
            content=f"Resumed and completed: {messages[-1].content.splitlines()[0]}"
        ))
    elif provider == "openai":
        try:
            worker_provider = OpenAICompatibleProvider.from_env()
        except ValueError as error:
            console.print(f"[red]Configuration error:[/red] {error}")
            raise typer.Exit(code=2) from error
    elif provider == "deepseek":
        try:
            worker_provider = OpenAICompatibleProvider.from_deepseek_env()
        except ValueError as error:
            console.print(f"[red]Configuration error:[/red] {error}")
            raise typer.Exit(code=2) from error
    else:
        console.print("[red]--provider must be 'mock', 'openai', or 'deepseek'[/red]")
        raise typer.Exit(code=2)
    worker = _runtime(repository, service, worker_provider, profiles)
    result, report = asyncio.run(service.resume(run_id, worker))
    if report.abandoned_tasks:
        console.print(
            "Recovered abandoned tasks: " + ", ".join(report.abandoned_tasks)
        )
    else:
        console.print("No abandoned RUNNING tasks found; continuing persisted DAG.")
    console.print(_task_table(repository, run_id))
    console.print(f"Run [bold]{run_id}[/bold]: [bold]{result}[/bold]")


@app.command()
def trace(run_id: str) -> None:
    """Show the ordered runtime trace for a run."""
    repository = _repository()
    table = Table(title=f"Trace · {run_id}")
    table.add_column("Time")
    table.add_column("Event")
    table.add_column("Task")
    table.add_column("Message")
    for event in repository.list_trace(run_id):
        table.add_row(
            event.created_at.astimezone().strftime("%H:%M:%S.%f")[:-3],
            event.event_type,
            event.task_id or "—",
            event.message,
        )
    console.print(table)


@app.command()
def replay(run_id: str) -> None:
    """Replay persisted execution events without re-running the LLM or tools."""
    repository = _repository()
    console.print(f"[bold]Replay · {run_id}[/bold]")
    for event in repository.list_trace(run_id):
        timestamp = event.created_at.astimezone().strftime("%H:%M:%S.%f")[:-3]
        task = f" [{event.task_id}]" if event.task_id else ""
        console.print(f"[dim]{timestamp}[/dim] {event.event_type}{task} · {event.message}")


@skill_app.command("list")
def skill_list() -> None:
    """List skill metadata without loading full skill instructions."""
    registry = SkillRegistry.discover(BUILTIN_SKILLS)
    table = Table(title="Skills")
    table.add_column("Name")
    table.add_column("Description")
    table.add_column("Path")
    for skill in registry.list():
        table.add_row(skill.name, skill.description, str(skill.path))
    console.print(table)


@skill_app.command("stats")
def skill_stats() -> None:
    """Show persisted invocation/review counts and the live Skill hash."""
    repository = _repository()
    runtime = SkillRuntime(SkillRegistry.discover(BUILTIN_SKILLS))
    persisted = {row["skill_name"]: row for row in repository.skill_stats()}
    table = Table(title="Skill evolution stats")
    table.add_column("Skill")
    table.add_column("Calls", justify="right")
    table.add_column("Reviews", justify="right")
    table.add_column("Current Version")
    for metadata in runtime.registry.list():
        row = persisted.get(metadata.name, {})
        table.add_row(
            metadata.name,
            str(row.get("calls", 0)),
            str(row.get("reviews", 0)),
            runtime.snapshot(metadata.name).content_hash[:12],
        )
    console.print(table)


@skill_app.command("history")
def skill_history(skill_name: str) -> None:
    """Show review decisions and version transitions for one Skill."""
    table = Table(title=f"Skill review history · {skill_name}")
    table.add_column("Batch")
    table.add_column("Calls")
    table.add_column("Status")
    table.add_column("Decision")
    table.add_column("Old")
    table.add_column("New")
    for review in _repository().list_skill_reviews(skill_name):
        table.add_row(
            str(review.batch_no),
            f"{review.from_sequence}-{review.to_sequence}",
            str(review.status),
            str(review.decision or "-"),
            review.base_skill_hash[:12],
            (review.candidate_skill_hash or "-")[:12],
        )
    console.print(table)


@skill_app.command("invocations")
def skill_invocations(skill_name: str) -> None:
    """Show the persisted execution summary for each invocation."""
    table = Table(title=f"Skill invocations · {skill_name}")
    table.add_column("Seq")
    table.add_column("Run / Task / Attempt")
    table.add_column("Status")
    table.add_column("Version")
    table.add_column("Tools")
    table.add_column("Duration")
    for item in _repository().list_skill_invocations(skill_name):
        summary = item.execution_summary
        table.add_row(
            str(item.sequence_no),
            f"{item.run_id} / {item.task_id} / {item.task_attempt}",
            str(item.status),
            item.skill_content_hash[:12],
            str(summary.get("tool_calls", "-")),
            f"{summary.get('duration_ms', '-')} ms",
        )
    console.print(table)


@skill_app.command("review")
def skill_review(
    skill_name: str,
    provider: str = typer.Option("deepseek", "--provider"),
) -> None:
    """Retry or process the next complete automatic review batch."""
    repository = _repository()
    profiles = builtin_profiles()
    runtime = SkillRuntime(SkillRegistry.discover(BUILTIN_SKILLS))
    try:
        online = _online_provider(provider)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    manager = _skill_evolution(repository, runtime, online, profiles)
    review = asyncio.run(manager.review_now(skill_name))
    if review is None:
        console.print("No complete review batch is available.")
        return
    console.print(
        f"Batch {review.batch_no}: {review.status} · {review.decision or '-'}"
    )


@demo_app.command("coding")
def coding_demo() -> None:
    """Run Search → Read → failing test → Patch → passing test."""
    repository = _repository()
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    provider = MockLLMProvider(responder=CodingDemoResponder())
    worker = _runtime(
        repository, service, provider, profiles, max_iterations=12
    )
    plan = coding_demo_plan()

    def prepare_repository(run_id: str) -> None:
        target = copy_demo_repository(
            DEMO_REPOSITORY, service.workspace.task_path(run_id, "fix")
        )
        console.print(f"Run: [bold]{run_id}[/bold]")
        console.print(f"Copied demo repository to {target}")

    console.print("[bold cyan]Workchestra · Coding Agent Demo[/bold cyan]")
    run_id, status = asyncio.run(service.execute(
        "Fix the failing test in the demo repository",
        plan,
        worker,
        on_run_created=prepare_repository,
    ))
    table = Table(title="Coding loop")
    table.add_column("Step")
    table.add_column("Tool")
    table.add_column("Evidence")
    for index, call in enumerate(repository.list_tool_calls(run_id), 1):
        evidence = "completed"
        if call.tool_name == "run_command" and isinstance(call.result, dict):
            evidence = f"exit_code={call.result.get('exit_code')}"
        elif call.error_type:
            evidence = f"{call.error_type}: {call.error_message}"
        table.add_row(str(index), call.tool_name, evidence)
    console.print(table)
    console.print(_task_table(repository, run_id))
    console.print(f"Run [bold]{run_id}[/bold]: [bold]{status}[/bold]")


@demo_app.command("document")
def document_demo() -> None:
    """Run parallel Document/Research workers and generate report.md."""
    repository = _repository()
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    worker = _runtime(
        repository,
        service,
        MockLLMProvider(responder=DocumentDemoResponder()),
        profiles,
        max_iterations=8,
    )
    console.print("[bold cyan]Workchestra · Document Demo[/bold cyan]")
    run_id, status = asyncio.run(service.execute(
        "分析 examples/docs 下的三个方案并生成对比报告",
        document_demo_plan(),
        worker,
        on_run_created=lambda value: console.print(f"Run: [bold]{value}[/bold]"),
    ))
    report = service.workspace.task_path(run_id, "report") / "report.md"
    console.print(_task_table(repository, run_id))
    console.print(f"Report: {report}")
    console.print(f"Artifacts: {len(repository.list_artifacts(run_id))}")
    console.print(f"Run [bold]{run_id}[/bold]: [bold]{status}[/bold]")


@artifact_app.command("list")
def artifact_list(
    run_id: str,
    task_id: str | None = typer.Option(None, "--task", help="Filter by task id"),
) -> None:
    """List artifact references without loading file contents."""
    repository = _repository()
    table = Table(title=f"Artifacts · {run_id}")
    table.add_column("ID")
    table.add_column("Task")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Path")
    table.add_column("Summary")
    for artifact in repository.list_artifacts(run_id, task_id):
        table.add_row(
            artifact.id, artifact.task_id, artifact.name, artifact.type,
            artifact.path, artifact.summary,
        )
    console.print(table)


@memory_app.command("list")
def memory_list(
    memory_type: str | None = typer.Option(None, "--type", help="profile or episodic"),
) -> None:
    repository = _repository()
    selected = MemoryType(memory_type.upper()) if memory_type else None
    table = Table(title="Memory")
    table.add_column("ID")
    table.add_column("Type")
    table.add_column("Content")
    for item in repository.list_memories(selected):
        table.add_row(str(item.id), item.type, item.content)
    console.print(table)


@memory_app.command("add")
def memory_add(
    content: str,
    memory_type: str = typer.Option("episodic", "--type", help="profile or episodic"),
) -> None:
    item = _repository().add_memory(MemoryType(memory_type.upper()), content)
    console.print(f"Added memory {item.id} ({item.type}).")


@memory_app.command("delete")
def memory_delete(memory_id: int) -> None:
    if not _repository().delete_memory(memory_id):
        raise typer.BadParameter(f"memory {memory_id} does not exist")
    console.print(f"Deleted memory {memory_id}.")


@instruction_app.command("list")
def instruction_list() -> None:
    table = Table(title="Personal instructions")
    table.add_column("ID")
    table.add_column("Instruction")
    for item in _repository().list_instructions():
        table.add_row(str(item.id), item.content)
    console.print(table)


@instruction_app.command("add")
def instruction_add(content: str) -> None:
    item = _repository().add_instruction(content)
    console.print(f"Added instruction {item.id}.")


@instruction_app.command("delete")
def instruction_delete(instruction_id: int) -> None:
    if not _repository().delete_instruction(instruction_id):
        raise typer.BadParameter(f"instruction {instruction_id} does not exist")
    console.print(f"Deleted instruction {instruction_id}.")


if __name__ == "__main__":
    app()
