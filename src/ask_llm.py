import urllib.request
import json
from typing import Optional, TypedDict, List

class Message(TypedDict):
    """Type definition for a chat message in /api/chat format."""
    role: str  # "user" or "assistant"
    content: str

def ask_llm(
    user_message: str,
    chat_history: Optional[List[Message]] = None,
    model: str = "llama3"
) -> str:
    """
    Send a message with chat history to the local Ollama LLM using /api/chat.
    
    Args:
        user_message: The user's message/question
        chat_history: List of previous messages in the conversation
        model: The Ollama model to use
    
    Returns:
        The LLM's response as a string
    """
    
    if chat_history is None:
        chat_history = []
    
    # Build messages for /api/chat endpoint
    messages: List[Message] = list(chat_history)  # Copy existing history
    messages.append({"role": "user", "content": user_message})
    
    # Ollama /api/chat endpoint parameters (with defaults)
    data: dict = {
        # Required
        "model": model,
        "messages": messages,
        
        # Response format
        "stream": False,  # Default: True. Set False to get complete response at once
        
        # Output control
        "num_predict": -1,  # Default: 128. Max tokens to generate. -1 = unlimited
        "format": None,  # "json" for JSON mode, None for default
        
        # Sampling parameters
        "temperature": 0.7,  # Default: 0.8. 0.0=deterministic, 1.0+=creative
        "top_k": 40,  # Default: 40. Only sample from top K tokens
        "top_p": 0.9,  # Default: 0.9. Nucleus sampling threshold
        "tfs_z": 1.0,  # Default: 1.0. Tail-free sampling
        "typical_p": 0.0,  # Default: 0.0. Typical probability sampling
        
        # Penalties
        "repeat_penalty": 1.1,  # Default: 1.1. Penalize repeated tokens
        "repeat_last_n": 64,  # Default: 64. How many tokens to look back for repeat penalty
        "presence_penalty": 0.0,  # Default: 0.0. Penalize tokens that appear in prompt
        "frequency_penalty": 0.0,  # Default: 0.0. Penalize based on frequency in response
        
        # Mirostat sampling (alternative to top-k/top-p)
        "mirostat": 0,  # Default: 0. 0=disabled, 1=Mirostat, 2=Mirostat 2.0
        "mirostat_tau": 5.0,  # Default: 5.0. Target entropy
        "mirostat_eta": 0.1,  # Default: 0.1. Learning rate
        
        # Special options
        "penalize_newline": True,  # Default: True. Penalize newlines
        "stop": None,  # List of strings where generation should stop
        
        # Advanced
        "seed": None,  # Seed for reproducibility
        "keep_alive": "5m",  # Keep model in memory for this duration
    }

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        response = urllib.request.urlopen(req)
        result = json.loads(response.read().decode("utf-8"))
        return result["message"]["content"]
    except Exception as e:
        return f"❌ Error: {str(e)}\nMake sure Ollama is running: ollama run llama3"

def main() -> None:
    """Interactive CLI for chatting with the local LLM using /api/chat."""
    print("=" * 60)
    print("🤖 Local LLM Chat (using /api/chat endpoint)")
    print("=" * 60)
    print("Type your messages below. Type 'exit' or 'quit' to stop.\n")
    
    chat_history: List[Message] = []
    
    while True:
        try:
            user_input: str = input("You: ").strip()
            
            if not user_input:
                print("⚠️  Please enter a message.\n")
                continue
            
            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 Goodbye!")
                break
            
            print("\n🔄 Thinking...\n")
            response: str = ask_llm(user_input, chat_history=chat_history)
            
            # Store exchange in chat history
            chat_history.append({"role": "user", "content": user_input})
            chat_history.append({"role": "assistant", "content": response})
            
            print(f"LLM: {response}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted. Goodbye!")
            break

if __name__ == "__main__":
    main()