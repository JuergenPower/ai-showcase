import urllib.request
import json
from typing import Optional, TypedDict, List

class ChatMessage(TypedDict):
    """Type definition for a chat message."""
    user: str
    response: str

def ask_llm(
    prompt: str,
    chat_history: Optional[List[ChatMessage]] = None,
    model: str = "llama3"
) -> str:
    """
    Send a prompt with chat history context to the local Ollama LLM.
    
    Args:
        prompt: The user's prompt/question
        chat_history: List of previous messages in the conversation
        model: The Ollama model to use
    
    Returns:
        The LLM's response as a string
    """
    
    if chat_history is None:
        chat_history = []
    
    # Build context from chat history
    context: str = ""
    for msg in chat_history:
        context += f"User: {msg['user']}\nAssistant: {msg['response']}\n\n"
    
    # Add the new prompt
    full_prompt: str = context + f"User: {prompt}\nAssistant:"
    
    data: dict = {
        "model": model,
        "prompt": full_prompt,
        "stream": False
    }

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        response = urllib.request.urlopen(req)
        result = json.loads(response.read().decode("utf-8"))
        return result["response"]
    except Exception as e:
        return f"❌ Error: {str(e)}\nMake sure Ollama is running: ollama run llama3"

def main() -> None:
    """Interactive CLI for chatting with the local LLM with context memory."""
    print("=" * 60)
    print("🤖 Local LLM Chat with Context Memory")
    print("=" * 60)
    print("Type your prompts below. Type 'exit' or 'quit' to stop.\n")
    
    chat_history: List[ChatMessage] = []
    
    while True:
        try:
            user_input: str = input("You: ").strip()
            
            if not user_input:
                print("⚠️  Please enter a prompt.\n")
                continue
            
            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 Goodbye!")
                break
            
            print("\n🔄 Thinking...\n")
            response: str = ask_llm(user_input, chat_history=chat_history)
            
            # Store in chat history
            chat_message: ChatMessage = {
                "user": user_input,
                "response": response
            }
            chat_history.append(chat_message)
            
            print(f"LLM: {response}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted. Goodbye!")
            break

if __name__ == "__main__":
    main()