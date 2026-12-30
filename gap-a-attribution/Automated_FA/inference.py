import os
import sys
import shutil
import argparse
import tempfile
import datetime
import traceback
import contextlib

from dotenv import load_dotenv
from openai import AzureOpenAI

# torch / transformers are only needed for the local Llama/Qwen models
try:
    import torch
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
except ImportError:
    torch = pipeline = AutoModelForCausalLM = AutoTokenizer = None

from Lib.utils import (
    all_at_once as gpt_all_at_once,
    step_by_step as gpt_step_by_step,
    binary_search as gpt_binary_search,
)
try:
    from Lib.local_model import (
        analyze_all_at_once_local,
        analyze_step_by_step_local,
        analyze_binary_search_local,
    )
except ImportError:
    analyze_all_at_once_local = analyze_step_by_step_local = analyze_binary_search_local = None

from Lib.llm_clients import build_client, PROVIDERS


KNOWN_GPT_MODELS = {"gpt-4o", "gpt4", "gpt4o-mini"}              # Azure OpenAI
LOCAL_LLAMA_ALIASES = {"llama-8b", "llama-70b"}
LOCAL_QWEN_ALIASES = {"qwen-7b", "qwen-72b"}
LOCAL_MODEL_ALIASES = LOCAL_LLAMA_ALIASES | LOCAL_QWEN_ALIASES

LOCAL_MODEL_MAP = {
    "llama-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-70b": "meta-llama/Llama-3.1-70B-Instruct",
    "qwen-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-72b": "Qwen/Qwen2.5-72B-Instruct",
}

API_FUNCS = {"all_at_once": gpt_all_at_once, "step_by_step": gpt_step_by_step, "binary_search": gpt_binary_search}
LOCAL_FUNCS = {"all_at_once": analyze_all_at_once_local, "step_by_step": analyze_step_by_step_local,
               "binary_search": analyze_binary_search_local}


class _Tee:
    """Write to several streams (used by --debug: file + terminal)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _num_key(name):
    return int("".join(ch for ch in name if ch.isdigit()) or 0)


def prepare_input_dir(directory, files, limit, tmp_root):
    """Return a directory with the selected files (copies), or the original if no selection."""
    if not files and not limit:
        return directory
    names = sorted((f for f in os.listdir(directory) if f.endswith(".json")), key=_num_key)
    if files:
        wanted = {(x if x.endswith(".json") else f"{x}.json") for x in files.split(",") if x.strip()}
        names = [n for n in names if n in wanted]
    if limit:
        names = names[:limit]
    if not names:
        sys.exit(f"No matching JSON files found in {directory}")
    sample_dir = os.path.join(tmp_root, "sample")
    os.makedirs(sample_dir, exist_ok=True)
    for n in names:
        shutil.copy(os.path.join(directory, n), os.path.join(sample_dir, n))
    print(f"Using {len(names)} file(s): {', '.join(names)}", file=sys.stderr)
    return sample_dir


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Analyze multi-agent chat history using specific models.")
    parser.add_argument("--method", type=str, required=True,
                        choices=["all_at_once", "step_by_step", "binary_search"],
                        help="The analysis method to use.")
    parser.add_argument("--model", type=str, required=True,
                        help=("Azure: gpt-4o|gpt4|gpt4o-mini. Local: llama-8b|llama-70b|qwen-7b|qwen-72b. "
                              "Otherwise any model id of --provider (e.g. gemini-3.5-flash-lite)."))
    parser.add_argument("--provider", type=str, default="gemini", choices=PROVIDERS,
                        help="API provider for non-Azure, non-local models. Default: gemini.")
    parser.add_argument("--fallback_models", type=str, default=os.getenv("LLM_FALLBACK_MODELS", ""),
                        help="Comma separated models of the same provider used when the main model's daily quota is gone.")
    parser.add_argument("--directory_path", type=str, default="../Who&When/Algorithm-Generated",
                        help="Directory with the JSON chat histories.")
    parser.add_argument("--is_handcrafted", type=str, default="False", choices=["True", "False"],
                        help="'True' for Hand-Crafted, 'False' for Algorithm-Generated.")
    parser.add_argument("--files", type=str, default="",
                        help="Only process these files, e.g. '1,2,5' (copied to a temp dir).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N files (after --files filtering).")
    parser.add_argument("--debug", action="store_true",
                        help="Mirror all output to the terminal and re-raise exceptions (use with the VS Code debugger).")

    # Azure OpenAI (original options)
    parser.add_argument("--api_key", type=str, default=None, help="Azure OpenAI key (or AZURE_OPENAI_API_KEY).")
    parser.add_argument("--azure_endpoint", type=str, default=None, help="Azure endpoint (or AZURE_OPENAI_ENDPOINT).")
    parser.add_argument("--api_version", type=str, default="2024-08-01-preview", help="Azure API version.")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Max tokens of the API response.")
    parser.add_argument("--device", type=str,
                        default="cuda:1" if (torch is not None and torch.cuda.is_available()) else "cpu",
                        help="Device for local models.")

    args = parser.parse_args()

    client_or_model_obj = None
    model_type = None        # 'gpt' (Azure) | 'api' (Gemini & co) | 'local'
    model_family = None
    model_id_or_deployment = args.model

    # ------------------------------------------------------------------ model setup
    if args.model in KNOWN_GPT_MODELS:
        model_type, model_family = "gpt", "gpt"
        print(f"Selected Azure GPT model: {args.model}")
        api_key = args.api_key or os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = args.azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not api_key:
            sys.exit("Error: --api_key or AZURE_OPENAI_API_KEY is required for Azure GPT models")
        if not endpoint:
            sys.exit("Error: --azure_endpoint or AZURE_OPENAI_ENDPOINT is required for Azure GPT models")
        try:
            client_or_model_obj = AzureOpenAI(api_key=api_key, api_version=args.api_version, azure_endpoint=endpoint)
            print(f"Initialized AzureOpenAI client for endpoint: {endpoint}")
        except Exception as e:
            sys.exit(f"Error initializing Azure OpenAI client: {e}")

    elif args.model in LOCAL_MODEL_ALIASES:
        model_type = "local"
        model_id_or_deployment = LOCAL_MODEL_MAP[args.model]
        if torch is None or analyze_all_at_once_local is None:
            sys.exit("Local models need torch + transformers (+ accelerate) and Lib/local_model.py.")
        if args.model in LOCAL_LLAMA_ALIASES:
            model_family = "llama"
            print(f"Selected local Llama model: {args.model} ({model_id_or_deployment}) on {args.device}")
            try:
                client_or_model_obj = pipeline("text-generation", model=model_id_or_deployment,
                                               model_kwargs={"torch_dtype": torch.bfloat16}, device=args.device)
            except Exception as e:
                sys.exit(f"Error initializing Llama pipeline for {model_id_or_deployment}: {e}")
        else:
            model_family = "qwen"
            print(f"Selected local Qwen model: {args.model} ({model_id_or_deployment}) on {args.device}")
            try:
                qwen_model = AutoModelForCausalLM.from_pretrained(model_id_or_deployment, torch_dtype="auto",
                                                                  device_map=args.device)
                qwen_tokenizer = AutoTokenizer.from_pretrained(model_id_or_deployment)
                client_or_model_obj = (qwen_model, qwen_tokenizer)
            except Exception as e:
                sys.exit(f"Error initializing Qwen model for {model_id_or_deployment}: {e}\n"
                         "Check VRAM/RAM and that transformers, torch and accelerate are installed.")

    else:
        model_type, model_family = "api", args.provider
        fallbacks = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
        print(f"Selected {args.provider} model: {args.model}  (fallbacks: {fallbacks or 'none'})")
        client_or_model_obj = build_client(args.provider, args.model, fallbacks)

    # ------------------------------------------------------------------ input / output
    is_hand = args.is_handcrafted == "True"
    tmp_root = tempfile.mkdtemp(prefix="wnw_")
    try:
        input_dir = prepare_input_dir(args.directory_path, args.files, args.limit, tmp_root)
        sample_suffix = "_sample" if input_dir != args.directory_path else ""

        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        suffix = "_handcrafted" if is_hand else "_alg_generated"
        safe_model = args.model.replace("/", "_").replace(":", "_")
        output_filepath = os.path.join(output_dir, f"{args.method}_{safe_model}{suffix}{sample_suffix}.txt")

        print(f"Analysis method: {args.method}")
        print(f"Model: {args.model} (family: {model_family})")
        print(f"Output will be saved to: {output_filepath}")

        try:
            with open(output_filepath, "w", encoding="utf-8") as output_file:
                target = _Tee(output_file, sys.stdout) if args.debug else output_file
                with contextlib.redirect_stdout(target):
                    print(f"--- Starting Analysis: {args.method} ---")
                    print(f"Timestamp: {datetime.datetime.now()}")
                    print(f"Model Family: {model_family}")
                    print(f"Model Used: {model_id_or_deployment}")
                    print(f"Input Directory: {args.directory_path}")
                    print(f"Is Handcrafted: {is_hand}")
                    print("-" * 20)

                    if model_type in ("gpt", "api"):
                        API_FUNCS[args.method](
                            client=client_or_model_obj,
                            directory_path=input_dir,
                            is_handcrafted=is_hand,
                            model=args.model,
                            max_tokens=args.max_tokens,
                        )
                    elif model_type == "local":
                        LOCAL_FUNCS[args.method](
                            model_obj=client_or_model_obj,
                            directory_path=input_dir,
                            is_handcrafted=is_hand,
                            model_family=model_family,
                        )
                    else:
                        print(f"Internal Error: unknown model_type '{model_type}'")

                    print("-" * 20)
                    print("--- Analysis Complete ---")
            print(f"Analysis finished. Output saved to {output_filepath}")
        except Exception:
            if args.debug:
                raise
            print("\n!!! An error occurred during analysis !!!", file=sys.stderr)
            traceback.print_exc()
        finally:
            stats = getattr(client_or_model_obj, "stats", None)
            if stats:
                print(f"[llm] stats: {stats}", file=sys.stderr)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
