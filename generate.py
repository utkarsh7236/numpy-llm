"""Recall a trained model from disk and sample text from it. No training happens here.

Usage: .venv/bin/python generate.py [message ...] [--temperature 0.5] [--tokens 400]
                                    [--model model.npz] [--seed 7237] [--raw]

Each message is wrapped as "User: <message>\\nAssistant:", the format the model was
trained on, and sampling stops when the model starts the next "User:" turn. --raw
continues the text as given instead. With no message, three example prompts are
sampled and written to results.txt.
"""

import argparse
from pathlib import Path

import numpy as np

import transformer

examples = ['What is the capital of France?',
            'Write a short poem about the ocean.',
            'Explain gravity to a child.']


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('messages', nargs='*', help='text to respond to')
    parser.add_argument('--model', default=transformer.model_file, help='saved weights')
    parser.add_argument('--temperature', type=float, default=transformer.temperature)
    parser.add_argument('--tokens', type=int, default=200, help='bytes to sample at most')
    parser.add_argument('--seed', type=int, default=transformer.seed + 1)
    parser.add_argument('--raw', action='store_true', help='continue the text as given')
    args = parser.parse_args()

    params, info = transformer.load_model(args.model)
    T, d = params['P'].shape
    print(f"Loaded {args.model}: T={T}, d={d}, h={params['W_1'].shape[1]}, "
          f"{sum(w.size for w in params.values()):,} parameters, "
          f"validation loss {info['val_loss']:.3f} at step {info['best_step']:,}\n")

    rng = np.random.default_rng(args.seed)
    stop = None if args.raw else '\nUser:'
    samples = []
    for message in args.messages or examples:
        prompt = message if args.raw else f'User: {message}\nAssistant:'
        text = transformer.generate(params, prompt, rng, args.tokens, args.temperature, stop)
        samples.append(f'Temperature {args.temperature}\n{text}')
        print(samples[-1], end='\n\n', flush=True)
    if not args.messages:
        Path('results.txt').write_text('\n\n'.join(samples) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
