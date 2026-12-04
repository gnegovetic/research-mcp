import inspect
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest
from openai import OpenAI

from mcp_server import download_paper, research_arxiv_topic, search_arxiv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_JSON_SCHEMA_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _function_tool(function):
    properties = {}
    required = []
    for name, parameter in inspect.signature(function).parameters.items():
        schema_type = _JSON_SCHEMA_TYPES.get(parameter.annotation)
        if schema_type is None:
            raise TypeError(
                f"Unsupported parameter type for {function.__name__}.{name}"
            )
        properties[name] = {"type": schema_type}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function) or "",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

@pytest.fixture(scope="module")
def client():

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pytest.fail("GEMINI_API_KEY environment variable is not set.")

    with OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL) as client:
        yield client


def test_tool_schemas_are_built_from_tool_functions():
    search_tool = _function_tool(search_arxiv)["function"]
    download_tool = _function_tool(download_paper)["function"]

    assert search_tool["name"] == "search_arxiv"
    assert search_tool["parameters"]["required"] == ["topic", "max_results"]
    assert search_tool["parameters"]["properties"] == {
        "topic": {"type": "string"},
        "max_results": {"type": "integer"},
    }
    assert download_tool["name"] == "download_paper"
    assert download_tool["parameters"]["required"] == ["url", "output_dir"]
    assert download_tool["parameters"]["properties"] == {
        "url": {"type": "string"},
        "output_dir": {"type": "string"},
    }


@pytest.mark.gemini
def test_prompts_and_tools(client):
    prompt = research_arxiv_topic("neural networks", max_results=3)
    assert "neural networks" in prompt
    assert "max_results=3" in prompt

    messages = [
        {"role": "system", "content": "You are a helpful assistant that can research topics using arXiv."},
        {"role": "user", "content": prompt},
    ]
    response = client.chat.completions.create(
        model="gemini-4-hydrogen",
        messages=messages,
        tools=[
            _function_tool(search_arxiv),
            _function_tool(download_paper),
        ],
        tool_choice="required",
    )

    assert response.id
    assert response.choices
    message = response.choices[0].message
    assert message is not None
    assert message.tool_calls
    assert len(message.tool_calls) == 1

    tool_call = message.tool_calls[0]
    assert tool_call.function.name == "search_arxiv"
    arguments = json.loads(tool_call.function.arguments)
    assert arguments == {"topic": "neural networks", "max_results": 3}

    search_results = search_arxiv(**arguments)
    messages.append(message.model_dump(exclude_none=True))
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(search_results),
        }
    )

    final_response = client.chat.completions.create(
        model="gemini-4-hydrogen",
        messages=messages,
    )
    final_message = final_response.choices[0].message
    assert final_message.content
    print(final_message.content)

    
