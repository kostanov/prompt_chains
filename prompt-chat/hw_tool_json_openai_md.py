import json
import argparse
import requests
from rich.console import Console
from rich.markdown import Markdown
import os
import sys

def read_json_file(file_path):
    try:
        with open(file_path, 'r') as file:
            return json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: The file '{file_path}' was not found.")
    except json.JSONDecodeError:
        raise ValueError(f"Error: The file '{file_path}' is not a valid JSON.")

def parse_prompt(data):
    if 'prompt' not in data:
        raise KeyError("Error: The JSON must contain a 'prompt' key.")
    return data['prompt']

def send_to_openai(model, parameters):
    url = f"https://api.openai.com/v1/engines/{model}/completions"
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
        "Content-Type": "application/json"
    }
    response = requests.post(url, headers=headers, json=parameters)
    if response.status_code != 200:
        raise Exception(f"Error: Received status code {response.status_code} from OpenAI API.")
    return response.json()

def format_markdown(response):
    return f"# Response\n\n{response['choices'][0]['text']}"

def output_response(output, console_output, output_file):
    if console_output:
        console = Console()
        console.print(Markdown(output))
    if output_file:
        with open(output_file, 'w') as file:
            file.write(output)

def main():
    parser = argparse.ArgumentParser(description="CLI utility to interact with OpenAI model")
    parser.add_argument("--input-file", type=str, required=True, help="Path to the input JSON file")
    parser.add_argument("--model", type=str, required=True, help="OpenAI model name")
    parser.add_argument("--parameters", type=str, required=True, help="JSON string of parameters for the model")
    parser.add_argument("--output-file", type=str, help="Path to the output file")
    parser.add_argument("--console-output", action='store_true', help="Output response to console")

    args = parser.parse_args()

    try:
        data = read_json_file(args.input_file)
        prompt = parse_prompt(data)
        parameters = json.loads(args.parameters)
        parameters['prompt'] = prompt

        response = send_to_openai(args.model, parameters)
        markdown_output = format_markdown(response)

        output_response(markdown_output, args.console_output, args.output_file)

    except Exception as e:
        print(e)
        return 1

    return 0

if __name__ == '__main__':
    sys.exit(main())