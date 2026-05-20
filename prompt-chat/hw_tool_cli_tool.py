import argparse
import sys
from rich.console import Console

def parse_arguments():
    parser = argparse.ArgumentParser(description="A simple CLI utility to print 'Hello, World!'")
    parser.add_argument('-f', '--file', type=str, help='Output to a specified file')
    return parser.parse_args()

def execute_print(output_file=None):
    console = Console()
    message = "Hello, World!"
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(message + '\n')
        console.print(f"Message written to {output_file}", style="bold green")
    else:
        console.print(message, style="bold green")

def main():
    try:
        args = parse_arguments()
        execute_print(args.file)
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())