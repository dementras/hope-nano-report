"""
Тест HOPE на тексте: оценка loss/PPL/top-1/top-5 и генерация продолжения.

Пример:
    python test_on_text.py --checkpoint C:\\path\\to\\hope_latest.pt "Once upon a time,"

Если файл hope_latest.pt лежит рядом со скриптом, --checkpoint можно не
указывать. Для чтения текста из stdin передайте "-" вместо текста.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hope_model import load_model  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "hope_latest.pt"),
        help="путь к hope_latest.pt (по умолчанию рядом со скриптом)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoding", default="gpt2")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--stateful",
        action="store_true",
        help="переносить память Titans/CMS между блоками при оценке",
    )
    parser.add_argument("--no-eval", action="store_true", help="не считать метрики")
    parser.add_argument(
        "--no-generate", action="store_true", help="не генерировать продолжение"
    )
    parser.add_argument("text", help="текст запроса или '-' для чтения из stdin")
    return parser


def get_tokenizer(encoding: str):
    try:
        import tiktoken
    except ImportError as exc:
        raise SystemExit("Нужен tiktoken: pip install tiktoken") from exc
    return tiktoken.get_encoding(encoding)


def detach_states(states):
    if states is None:
        return None
    if isinstance(states, torch.Tensor):
        return states.detach()
    if isinstance(states, (list, tuple)):
        return type(states)(detach_states(item) for item in states)
    return states


@torch.no_grad()
def evaluate_text(
    model: torch.nn.Module,
    ids: list[int],
    block_size: int,
    *,
    stateful: bool = False,
    device: str = "cpu",
) -> dict:
    """Считает cross-entropy, PPL, top-1 и top-5 по блокам длины block_size."""
    states = None
    loss_sum = 0.0
    top1 = top5 = total = blocks = 0
    for start in range(0, len(ids) - 1, block_size):
        chunk = ids[start : start + block_size + 1]
        if len(chunk) < 2:
            break
        x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
        logits, loss, new_states = model(
            x,
            y,
            states=states if stateful else None,
            pos_offset=start,
        )
        loss_sum += float(loss.item()) * y.numel()
        total += y.numel()
        top = logits.topk(5, dim=-1).indices
        top1 += int((top[..., 0] == y).sum().item())
        top5 += int((top == y.unsqueeze(-1)).any(dim=-1).sum().item())
        blocks += 1
        if stateful:
            states = detach_states(new_states)

    mean_loss = loss_sum / total
    return {
        "loss": mean_loss,
        "ppl": math.exp(mean_loss) if mean_loss < 709 else float("inf"),
        "top1": top1 / total,
        "top5": top5 / total,
        "tokens": total,
        "blocks": blocks,
    }


def generate_text(
    model: torch.nn.Module,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = 1337,
    device: str = "cpu",
) -> list[int]:
    """Генерирует продолжение; seed изолирован от глобального RNG."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1 or None")
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    devices = []
    if torch.device(device).type == "cuda":
        devices = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
        output = model.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
    return output[0].tolist()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    text = sys.stdin.read().strip() if args.text == "-" else args.text
    if not text:
        raise SystemExit("Пустой текст")

    tokenizer = get_tokenizer(args.encoding)
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise SystemExit("Нужно минимум два токена")

    model, config, checkpoint = load_model(args.checkpoint, device=args.device)
    parameters = sum(item.numel() for item in model.parameters())
    print(f"Чекпоинт:   {args.checkpoint}")
    print(f"Параметров: {parameters:,}")
    print(
        f"Конфиг:     block_size={config.block_size}, "
        f"chunk_size={config.chunk_size}, n_layer={config.n_layer}, "
        f"n_embd={config.n_embd}, n_head={config.n_head}"
    )
    print(f"Обучение:   iter_num={checkpoint.get('iter_num')}")
    print(f"Токенов:    {len(ids)}")

    if not args.no_eval:
        metrics = evaluate_text(
            model,
            ids,
            config.block_size,
            stateful=args.stateful,
            device=args.device,
        )
        mode = "stateful" if args.stateful else "independent"
        print(f"\nОценка текста ({mode}):")
        print(f"  loss:   {metrics['loss']:.4f}")
        print(f"  PPL:    {metrics['ppl']:.2f}")
        print(f"  top-1:  {metrics['top1'] * 100:.2f}%")
        print(f"  top-5:  {metrics['top5'] * 100:.2f}%")
        print(f"  токенов: {metrics['tokens']}, блоков: {metrics['blocks']}")

    if not args.no_generate:
        output_ids = generate_text(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            device=args.device,
        )
        print(f"\nГенерация (temperature={args.temperature}, top_k={args.top_k}, seed={args.seed}):")
        print(tokenizer.decode(output_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
