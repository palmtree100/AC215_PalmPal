import argparse
import asyncio
import base64
import json
import mimetypes
import os
from pathlib import Path
import sys

from agents import Agent, Runner
from agents.mcp import MCPServerStdio


INSTRUCTIONS = (
    "You are PalmPal, an assistant for palm-tree identification and questions. "
    "Use the PalmPal MCP tools when needed. For identification results, report "
    "the predicted species and confidence clearly. For palm questions, use the "
    "chat tool and distinguish its sourced answer from general guidance."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the PalmPal AI agent.")
    parser.add_argument("question", nargs="*", help="Question for the PalmPal agent")
    parser.add_argument("--image", type=Path, help="JPEG or PNG image to identify")
    parser.add_argument(
        "--api-url",
        default=os.getenv("PALMPAL_API_URL", "http://host.docker.internal:8805"),
        help="PalmPal API URL reachable from the MCP container",
    )
    parser.add_argument(
        "--docker-image",
        default=os.getenv("PALMPAL_MCP_IMAGE", "palmpal-mcp:local"),
        help="Docker image containing palmpal_mcp_server.py",
    )
    parser.add_argument(
        "--docker-network",
        help="Optional Docker network when the PalmPal API runs in another container",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        help="OpenAI model used by the agent",
    )
    return parser.parse_args()


def build_server_params(args: argparse.Namespace) -> dict[str, object]:
    if os.getenv("PALMPAL_MCP_MODE") == "local":
        server_env = os.environ.copy()
        server_env["PALMPAL_API_URL"] = args.api_url
        return {
            "command": sys.executable,
            "args": [str(Path(__file__).with_name("palmpal_mcp_server.py"))],
            "env": server_env,
        }

    docker_args = [
        "run",
        "--rm",
        "-i",
        "-e",
        f"PALMPAL_API_URL={args.api_url.rstrip('/')}",
    ]
    if args.docker_network:
        docker_args.extend(["--network", args.docker_network])
    docker_args.append(args.docker_image)
    return {"command": "docker", "args": docker_args}


def get_tool_result_text(result: object) -> str:
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    content = getattr(result, "content", [])
    return "\n".join(item.text for item in content if hasattr(item, "text"))


async def run_agent(args: argparse.Namespace) -> None:
    question = " ".join(args.question).strip()
    if not question and args.image is None:
        raise SystemExit("Provide a question or an image with --image.")

    async with MCPServerStdio(
        name="PalmPal MCP",
        params=build_server_params(args),
    ) as palmpal_mcp:
        if args.image is not None:
            if not args.image.is_file():
                raise FileNotFoundError(f"Image not found: {args.image}")
            mime_type = mimetypes.guess_type(args.image.name)[0]
            if mime_type not in {"image/jpeg", "image/png"}:
                raise ValueError("Image must be a JPEG or PNG file.")

            image_base64 = base64.b64encode(args.image.read_bytes()).decode("ascii")
            result = await palmpal_mcp.call_tool(
                "identify",
                {"image_base64": image_base64, "mime_type": mime_type},
            )
            identification = get_tool_result_text(result)
            if not question:
                print(identification)
                return
            question = (
                f"PalmPal identification result: {identification}\n"
                f"User question: {question}"
            )

        agent = Agent(
            name="PalmPal Agent",
            instructions=INSTRUCTIONS,
            model=args.model,
            mcp_servers=[palmpal_mcp],
        )
        result = await Runner.run(agent, question)
        print(result.final_output)


def main() -> None:
    args = parse_args()
    asyncio.run(run_agent(args))


if __name__ == "__main__":
    main()