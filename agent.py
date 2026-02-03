import os 
from typing import List 

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

CACHE_DIR = os.environ.get("HF_HOME", None)

class Agent:
    def __init__(self,
                 model_name) -> None:
        print(f"Loading tokenizer for {model_name}...")
        # Load the tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            cache_dir=CACHE_DIR
        )
        
        # Set pad_token if not exists (some models don't have it)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Loading model {model_name}... (This may take a few minutes, please be patient)")
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Try to use 8-bit quantization to reduce memory usage
        # This reduces memory by ~50% compared to float32
        try:
            if torch.cuda.is_available():
                # Use float16 on GPU (no quantization needed, but can use 8-bit if desired)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    cache_dir=CACHE_DIR,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
            else:
                # Try 8-bit quantization on CPU (may not be supported, will fallback)
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    cache_dir=CACHE_DIR,
                    quantization_config=quantization_config,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
        except Exception as e:
            # Fallback to standard loading if quantization fails
            print(f"Quantization not available, using standard loading: {e}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=CACHE_DIR,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True
            )
            if not torch.cuda.is_available():
                self.model.to(self.device)
        
        print("Model loaded successfully!")
        
        # Set model to evaluation mode
        self.model.eval()
        
        self.model_name = model_name 

    def generate_response(self, prompt: str) -> str:
        """
        Generate a response given a prompt without constraints.
        Uses model.generate() to generate text freely.
        """
        # Encode the prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the action part (everything after "Action:")
        if "Action:" in generated_text:
            action = generated_text.split("Action:")[-1].strip()
            # Remove any trailing text that might be generated after the action
            # Try to extract just the action (e.g., "go to kitchen", "pick up knife")
            lines = action.split('\n')
            if lines:
                action = lines[0].strip()
        else:
            # If "Action:" not found, try to extract action from the generated text
            # Look for patterns like "go to", "pick up", "drop"
            action = generated_text[len(prompt):].strip()
            lines = action.split('\n')
            if lines:
                action = lines[0].strip()
        
        return action 

    def generate_constrained_response(self, prompt: str, valid_actions: List[str]) -> str:
        """
        Generate a response by scoring each valid action and selecting the best one.
        This implements the SayCan approach: the LLM scores each action based on
        how well it contributes to completing the instruction.
        """
        if not valid_actions:
            raise ValueError("No valid actions provided")
        
        # Encode the prompt to get its length
        prompt_inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_length = prompt_inputs['input_ids'].shape[1]
        
        scores = []
        
        # Score each valid action
        for action in valid_actions:
            # Construct the full text: prompt + action
            full_text = prompt + " " + action
            
            # Encode the full text
            inputs = self.tokenizer(full_text, return_tensors="pt").to(self.device)
            input_ids = inputs['input_ids']
            
            # Get model outputs (logits)
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits  # Shape: [batch_size, seq_len, vocab_size]
            
            # Calculate log probability for the action part
            # We need to compute P(action | prompt)
            # This is done by computing the log probability of each token in the action
            # Get log probabilities for each position
            log_probs = F.log_softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]
            
            # Calculate the log probability of the action tokens
            # We compute the probability of each token given the previous context
            # logits[i] predicts token[i+1], so for token at position i, we use logits[i-1]
            action_log_prob = 0.0
            action_tokens = input_ids[0][prompt_length:]  # Tokens corresponding to the action
            
            for i, token_id in enumerate(action_tokens):
                # Position in the full sequence
                token_pos = prompt_length + i
                # The logit at position token_pos-1 predicts the token at position token_pos
                if token_pos > 0:
                    token_log_prob = log_probs[0][token_pos - 1][token_id].item()
                    action_log_prob += token_log_prob
            
            scores.append(action_log_prob)
        
        # Select the action with the highest score
        best_idx = scores.index(max(scores))
        return valid_actions[best_idx] 
