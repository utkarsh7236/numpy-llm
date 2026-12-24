"""Recall a trained model from disk and sample text from it. No training happens here.

Usage: .venv/bin/python generate.py [message ...] [--temperature 0.7] [--tokens 2000]
                                    [--model model.npz] [--seed 7237] [--raw] [--chat]

Each message is wrapped as "User: <message>\\nAssistant:", the format the model was
trained on, and sampling stops when the model starts the next "User:" turn. Replies are
shown chat-style: the speaker on its own line, then the reply without surrounding
whitespace, wrapped to the terminal. --raw continues the text as given instead. With no message, three example prompts are
sampled and written to results.txt. --chat reads one message at a time from the
terminal and replies to each until an empty line, "exit" or Ctrl-D. Every message is
answered on its own: earlier turns are not fed back in.
"""

import argparse
import shutil
import textwrap
from pathlib import Path

import numpy as np

import transformer

examples = ['What is the capital of France?',
            'Write a short poem about the ocean.',
            'Explain gravity to a child.']


def reply(params, message, rng, args):
    """Sample a response to one message and return only the new text."""
    prompt = message if args.raw else f'User: {message}\nAssistant:'
    stop = None if args.raw else '\nUser:'
    text = transformer.generate(params, prompt, rng, args.tokens, args.temperature, stop)
    text = text[len(prompt):]
    return text if args.raw else text.strip()


def layout(text):
    """Lay out a reply under its speaker label, wrapped at word boundaries.

    Line breaks and indentation in the reply are kept, so lists and code survive.
    """
    width = min(shutil.get_terminal_size().columns, 100)
    lines = [textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False,
                           subsequent_indent=line[:len(line) - len(line.lstrip())])
             if len(line) > width else line for line in text.split('\n')]
    return 'Assistant:\n' + ('\n'.join(lines) or '(empty reply)')


def chat(params, rng, args):
    print('Type a message and press Enter. An empty line, "exit" or Ctrl-D quits.\n')
    while True:
        try:
            message = input('> ' if args.raw else 'You: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message or message.lower() in ('exit', 'quit'):
            return
        text = reply(params, message, rng, args)
        print(f'{text}\n' if args.raw else f'\n{layout(text)}\n', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('messages', nargs='*', help='text to respond to')
    parser.add_argument('--model', default=transformer.model_file, help='saved weights')
    parser.add_argument('--temperature', type=float, default=transformer.temperature)
    parser.add_argument('--tokens', type=int, default=2000, help='bytes to sample at most')
    parser.add_argument('--seed', type=int, default=transformer.seed + 1)
    parser.add_argument('--raw', action='store_true', help='continue the text as given')
    parser.add_argument('--chat', action='store_true', help='reply to messages typed one at a time')
    args = parser.parse_args()

    try:
        params, info = transformer.load_model(args.model)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(error)
    T, d = params['P'].shape
    print(f"Loaded {args.model}: {transformer.n_blocks} blocks, {transformer.n_heads} heads, "
          f"T={T}, d={d}, h={params['W_up1'].shape[1]}, "
          f"{sum(w.size for w in params.values()):,} parameters, "
          f"validation loss {info['val_loss']:.3f} at step {info['best_step']:,}\n")

    rng = np.random.default_rng(args.seed)
    if args.chat:
        return chat(params, rng, args)
    samples = []
    for message in args.messages or examples:
        text = reply(params, message, rng, args)
        shown = message + text if args.raw else f'You: {message}\n\n{layout(text)}'
        samples.append(f'Temperature {args.temperature}\n{shown}')
        print(samples[-1], end='\n\n', flush=True)
    if not args.messages:
        Path('results.txt').write_text('\n\n'.join(samples) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
