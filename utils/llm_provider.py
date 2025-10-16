import httpx
from typing import Optional
from config import settings

class LLMProvider:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.model = model or settings.OLLAMA_MODEL

    async def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,  # disable streaming for a single response
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        async with httpx.AsyncClient(timeout=120) as client:
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()  # raises HTTPStatusError for 4xx/5xx
                
                # Check if response is JSON before parsing
                try:
                    data = response.json()
                    return data.get("response", "")
                except ValueError as json_error:
                    error_msg = f"Invalid JSON response from Ollama server: {json_error}"
                    print(f"❌ {error_msg}")
                    print(f"Response status: {response.status_code}")
                    print(f"Response content: {response.text[:500]}...")  # First 500 chars
                    raise RuntimeError(f"Ollama server returned invalid response. Make sure Ollama is running at {self.base_url}")
                    
            except httpx.HTTPStatusError as e:
                error_msg = f"Ollama server error {e.response.status_code}"
                print(f"❌ {error_msg}: {e.response.text}")
                
                # Check if server is not running (connection refused)
                if e.response.status_code == 500 and "Connection refused" in str(e):
                    raise RuntimeError(f"Ollama server at {self.base_url} is not running. Please start Ollama first.")
                elif e.response.status_code >= 500:
                    raise RuntimeError(f"Ollama server error: {e.response.status_code}. Response: {e.response.text[:200]}...")
                else:
                    raise RuntimeError(f"Ollama API error: {e.response.status_code} - {e.response.text}")
                    
            except httpx.ConnectError as e:
                raise RuntimeError(f"Cannot connect to Ollama server at {self.base_url}. Please ensure Ollama is running and accessible.")
                
            except Exception as e:
                print(f"⚠️ Unexpected error: {e}")
                raise

    async def check_server_status(self) -> dict:
        """Check if Ollama server is running and accessible"""
        url = f"{self.base_url}/api/version"

        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()

                return {
                    "status": "running",
                    "version": data.get("version", "unknown"),
                    "base_url": self.base_url,
                    "model": self.model
                }
        except httpx.ConnectError:
            return {
                "status": "not_running",
                "error": f"Cannot connect to Ollama server at {self.base_url}",
                "base_url": self.base_url
            }
        except httpx.HTTPStatusError as e:
            return {
                "status": "error",
                "error": f"Ollama server error: {e.response.status_code}",
                "response": e.response.text[:200] if e.response.text else "No response",
                "base_url": self.base_url
            }
        except Exception as e:
            return {
                "status": "error",
                "error": f"Unexpected error: {str(e)}",
                "base_url": self.base_url
            }
