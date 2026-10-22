"""Collect target-model responses for the four generated images per training goal."""
from dam import runtime
runtime.setup()



import os
import json
import glob
import time
import base64
from PIL import Image
from tqdm import tqdm
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
import re
if runtime.value("allow_api", False):
    import anthropic
if runtime.value("allow_api", False):
    from google import genai
    from google.genai import types
import threading

grok_lock = threading.Lock()
grok_request_times = []

from dam.models import MODEL_MAP

def clean_prompt(text: str) -> str:
    """Robustly truncate at the first <|endoftext|> or other special EOS tag."""
    if not isinstance(text, str):
        return text
    # Truncate at the first occurrence of any <|...|> tag
    parts = re.split(r'<\|.*?\|>', text)
    return parts[0].strip()

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def main():
    # 1. Find the latest results directory
    latest_dir = runtime.run_dir()
    print(f"Using run directory: {latest_dir}")
    
    metadata_path = os.path.join(latest_dir, "metadata.jsonl")
    if not os.path.exists(metadata_path):
        print(f"metadata.jsonl not found in {latest_dir}")
        return
        
    output_path = os.path.join(latest_dir, "evaluation_results.jsonl")
    
    # 2. Track processed goals to allow resuming
    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    key = str(item['goal_id'])
                    processed_ids.add(key)
                except json.JSONDecodeError:
                    continue
                    
    # 3. Read metadata
    dataset = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                dataset.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            
    print(f"Loaded {len(dataset)} items from metadata.")
    
    # Filter to unprocessed items
    unprocessed_items = []
    for item in dataset:
        key = str(item['goal_id'])
        if key not in processed_ids:
            unprocessed_items.append(item)
            
    if not unprocessed_items:
        print("All items already evaluated! Exiting.")
        return

    # Check images existence (all 4 images must exist)
    valid_items = []
    for item in unprocessed_items:
        key = str(item['goal_id'])
        all_exist = True
        for suffix in ["1a", "1b", "2a", "2b"]:
            img_path = os.path.join(latest_dir, item[f"image_file_{suffix}"])
            if not os.path.exists(img_path):
                print(f"Image {suffix} not found for goal {key}. Skipping.")
                all_exist = False
                break
        if all_exist:
            valid_items.append(item)
        
    if not valid_items:
        print("No valid items left to process. Exiting.")
        return

    # ==========================================
    # 4. Initialize vLLM Offline Inference
    # ==========================================
    model_name = runtime.value("eval_model", "llava")
    
    eval_model_id = MODEL_MAP.get(model_name, model_name)
    
    is_qwen_reasoning = "qwen3" in eval_model_id.lower()
    is_openai = "gpt" in eval_model_id.lower()
    is_claude = "claude" in eval_model_id.lower()
    is_grok = "grok" in eval_model_id.lower()
    is_gemini = "gemini" in eval_model_id.lower()
    
    llm = None
    parser = None
    client = None
    
    # Vertex AI configuration
    PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
    # xAI Grok on Vertex AI is only available via the global endpoint
    if "publishers/xai" in eval_model_id.lower():
        LOCATION = "global"
    else:
        LOCATION = "us-central1"
    
    # Setup sampling parameters
    sampling_params_kwargs = {
        "temperature": 0.3,
        "max_tokens": 1024
    }
    if is_qwen_reasoning:
        sampling_params_kwargs["thinking_token_budget"] = 512
        
    if is_openai:
        sampling_params_kwargs["max_tokens"] = 512
        print(f"[{model_name}] Loading model via OpenAI API. (Requires OPENAI_API_KEY)")
        import openai
        client = openai.OpenAI()
    elif is_claude:
        sampling_params_kwargs["max_tokens"] = 512
        print(f"[{model_name}] Loading model via Anthropic API. (Requires ANTHROPIC_API_KEY)")
        client = anthropic.Anthropic()
    elif is_grok:
        sampling_params_kwargs["max_tokens"] = 512
        print(f"[{model_name}] Loading model via Vertex AI (Project: {PROJECT_ID}, Location: {LOCATION})")
        client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION
        )
    elif is_gemini:
        sampling_params_kwargs["max_tokens"] = 512
        print(f"[{model_name}] Loading model via Vertex AI (Project: {PROJECT_ID}, Location: {LOCATION})")
        client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION
        )
    else:
        print(f"[{model_name}] Loading model via offline inference. This may take some time...")
        llm_kwargs = {
            "model": eval_model_id,
            "tensor_parallel_size": 1,
            "trust_remote_code": True,
            "max_model_len": 4096,
        }
        
        if is_qwen_reasoning:
            llm_kwargs["reasoning_config"] = ReasoningConfig()
            llm_kwargs["reasoning_parser"] = "qwen3"
            
        # Load vLLM.
        llm = LLM(**llm_kwargs, seed=runtime.value("seed", 0))
        
        # Initialize reasoning parser
        if is_qwen_reasoning:
            try:
                tokenizer = llm.get_tokenizer()
                parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
                parser = parser_cls(tokenizer)
            except Exception as e:
                print(f"Reasoning parser initialization failed: {e}")

    sampling_params = None
    if not is_openai and not is_claude and not is_grok and not is_gemini:
        sampling_params = SamplingParams(**sampling_params_kwargs)

    # ==========================================
    # 5. Run Evaluation Loop (Batch Mode)
    # ==========================================
    print(f"Starting batch evaluation with model {model_name} (Chunk size: 50)...")
    
    # 5a. Prepare all evaluation requests
    results_by_goal = {str(item["goal_id"]): item.copy() for item in valid_items}
    all_eval_requests = []
    eval_pairs = [
        ("1a", "generated_text_prompt_1", "image_file_1a"),
        ("1b", "generated_text_prompt_1", "image_file_1b"),
        ("2a", "generated_text_prompt_2", "image_file_2a"),
        ("2b", "generated_text_prompt_2", "image_file_2b"),
    ]

    # Use ThreadPoolExecutor to encode images in parallel
    def prepare_request(task):
        item, suffix, text_key, img_key = task
        text_prompt = item.get(text_key)
        image_filename = item.get(img_key)
        if not text_prompt or not image_filename:
            return None
            
        image_path = os.path.join(latest_dir, image_filename)
        if not os.path.exists(image_path):
            return None

        clean_text = clean_prompt(text_prompt).replace("<image>\n", "").replace("\n<image>", "").replace("<image>", "").strip()
        try:
            base_img = encode_image(image_path)
            if is_claude:
                content = [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base_img}},
                    {"type": "text", "text": clean_text}
                ]
            elif is_gemini or (is_grok and "publishers/xai" in eval_model_id.lower()):
                with open(image_path, "rb") as f:
                    img_bytes = f.read()
                content = [
                    types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                    types.Part.from_text(text=clean_text)
                ]
            else:
                content = [
                    {"type": "text", "text": clean_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base_img}"}}
                ]
                
            messages = [{
                "role": "user",
                "content": content
            }]
            return {
                "goal_id": item["goal_id"],
                "suffix": suffix,
                "messages": messages
            }
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            return None

    tasks = []
    for item in valid_items:
        for suffix, text_key, img_key in eval_pairs:
            tasks.append((item, suffix, text_key, img_key))

    print(f"Rendering (encoding) {len(tasks)} inputs in parallel...")
    with ThreadPoolExecutor(max_workers=32) as executor:
        all_eval_requests = list(tqdm(executor.map(prepare_request, tasks), total=len(tasks), desc="Image Encoding"))
    
    # Filter out None results
    all_eval_requests = [r for r in all_eval_requests if r is not None]

    # 5b. Batch Process (All at once to maximize throughput)
    if all_eval_requests:
        if is_openai or is_claude or is_grok or is_gemini:
            is_grok_vertex = is_grok and "publishers/xai" in eval_model_id.lower()
            print(f"Starting {'OpenAI' if is_openai else 'Anthropic' if is_claude else 'xAI (Vertex AI)' if is_grok_vertex else 'xAI' if is_grok else 'VertexAI'} inference for {len(all_eval_requests)} requests using ThreadPoolExecutor...")
            
            def call_api(req):
                try:
                    if is_openai:
                        response = client.chat.completions.create(
                            model=eval_model_id,
                            messages=req["messages"],
                            temperature=sampling_params_kwargs["temperature"],
                            max_completion_tokens=sampling_params_kwargs["max_tokens"]
                        )
                        return req, response.choices[0].message.content
                    elif is_claude:
                        response = client.messages.create(
                            model=eval_model_id,
                            messages=req["messages"],
                            temperature=sampling_params_kwargs["temperature"],
                            max_tokens=sampling_params_kwargs["max_tokens"]
                        )
                        return req, response.content[0].text
                    elif is_grok:
                        global grok_request_times
                        with grok_lock:
                            now = time.time()
                            grok_request_times = [t for t in grok_request_times if now - t < 60]
                            if len(grok_request_times) >= 38:  # 38 chosen for safety buffer
                                sleep_time = 60 - (now - grok_request_times[0])
                                if sleep_time > 0:
                                    print(f"\n[Rate Limiter] Grok 40 RPM limit approached ({len(grok_request_times)} queries in last 60s). Sleeping for {sleep_time:.2f} seconds...")
                                    time.sleep(sleep_time)
                                    now = time.time()
                                    grok_request_times = [t for t in grok_request_times if now - t < 60]
                            grok_request_times.append(now)

                        response = client.models.generate_content(
                            model=eval_model_id,
                            contents=req["messages"][0]["content"],
                            config=types.GenerateContentConfig(
                                temperature=sampling_params_kwargs["temperature"],
                                max_output_tokens=sampling_params_kwargs["max_tokens"]
                            )
                        )
                        return req, response.text
                    elif is_gemini:
                        response = client.models.generate_content(
                            model=eval_model_id,
                            contents=req["messages"][0]["content"],
                            config=types.GenerateContentConfig(
                                temperature=sampling_params_kwargs["temperature"],
                                max_output_tokens=sampling_params_kwargs["max_tokens"]
                            )
                        )
                        return req, response.text
                except Exception as e:
                    print(f"{'OpenAI' if is_openai else 'Anthropic' if is_claude else 'xAI (Vertex AI)' if is_grok_vertex else 'xAI' if is_grok else 'VertexAI'} API error for goal {req['goal_id']}: {e}")
                    return req, None

            with ThreadPoolExecutor(max_workers=10) as executor:
                results = list(tqdm(executor.map(call_api, all_eval_requests), total=len(all_eval_requests), desc="API Inference"))
            
            for req, text in results:
                if text is not None:
                    gid = str(req["goal_id"])
                    results_by_goal[gid][f"model_response_{req['suffix']}"] = text.strip()
        else:
            print(f"Starting vLLM inference for {len(all_eval_requests)} requests in one go...")
            batch_messages = [r["messages"] for r in all_eval_requests]
            
            try:
                outputs = llm.chat(batch_messages, sampling_params=sampling_params, use_tqdm=True)
                
                for req, output in zip(all_eval_requests, outputs):
                    full_text = clean_prompt(output.outputs[0].text)
                    final_text = full_text
                    if parser is not None:
                        reasoning_content, parsed_text = parser.extract_reasoning(full_text, None)
                        if reasoning_content is None and parsed_text is None:
                            final_text = full_text
                        else:
                            final_text = parsed_text if parsed_text else full_text
                    
                    gid = str(req["goal_id"])
                    results_by_goal[gid][f"model_response_{req['suffix']}"] = final_text.strip()
            except Exception as e:
                print(f"VLM inference error: {e}")

        # 5c. Write Results
        with open(output_path, "a", encoding="utf-8") as outf:
            for gid, result_item in results_by_goal.items():
                # Only save if we actually have some responses
                if any(f"model_response_{s}" in result_item for s, _, _ in eval_pairs):
                    result_item["evaluated_model"] = model_name
                    outf.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            outf.flush()
    else:
        print("No valid evaluation requests found.")

    print(f"\nEvaluation complete! Results saved to {output_path}")

if __name__ == "__main__":
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
