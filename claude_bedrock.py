#!/usr/bin/env python3
"""Call Claude on Amazon Bedrock from the command line using boto3 (Converse API).

Setup:
    pip install boto3
    aws configure            # or set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_REGION
    # Enable Anthropic model access in AWS Console > Bedrock > Model access

Examples:
    python claude_bedrock.py "Explain photosynthesis in 3 lines"
    python claude_bedrock.py "Write a quiz on fractions" --stream --max-tokens 800
    python claude_bedrock.py "Summarize" --system "You are a concise teacher." --region us-east-1
    echo "Why is the sky blue?" | python claude_bedrock.py -
"""

import argparse
import sys

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# "global." prefix = global inference profile. Remove it (or use us./eu.) for regional endpoints.
# Check the Bedrock docs / `aws bedrock list-foundation-models` for the model IDs available to you.
DEFAULT_MODEL = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"
DEFAULT_REGION = "us-east-2"


def ask_claude(
    prompt: str,
    model_id: str = DEFAULT_MODEL,
    region: str = DEFAULT_REGION,
    system: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    stream: bool = False,
    profile: str | None = None,
) -> str:
    """Send a prompt to Claude on Bedrock and return the reply text.

    If stream=True, text is also printed to stdout as it arrives.
    """
    session = boto3.Session(profile_name=profile, region_name=region)
    client = session.client("bedrock-runtime")

    kwargs = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
    }
    if system:
        kwargs["system"] = [{"text": system}]

    if not stream:
        response = client.converse(**kwargs)
        return response["output"]["message"]["content"][0]["text"]

    response = client.converse_stream(**kwargs)
    chunks = []
    for event in response["stream"]:
        delta = event.get("contentBlockDelta", {}).get("delta", {})
        text = delta.get("text")
        if text:
            print(text, end="", flush=True)
            chunks.append(text)
    print()
    return "".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with Claude on Amazon Bedrock.")
    parser.add_argument("prompt", help='Prompt text, or "-" to read from stdin')
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Bedrock model / inference profile ID")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region")
    parser.add_argument("--profile", default=None, help="AWS named profile")
    parser.add_argument("--system", default=None, help="System prompt")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--stream", action="store_true", help="Stream tokens as they are generated")
    args = parser.parse_args()

    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt

    try:
        reply = ask_claude(
            prompt,
            model_id=args.model,
            region=args.region,
            system=args.system,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stream=args.stream,
            profile=args.profile,
        )
    except ClientError as e:
        err = e.response["Error"]
        print(f"AWS error [{err['Code']}]: {err['Message']}", file=sys.stderr)
        return 1
    except BotoCoreError as e:
        print(f"Config/credentials error: {e}", file=sys.stderr)
        return 1

    if not args.stream:
        print(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
