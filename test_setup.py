"""
Setup Verification Script for Local RAG System
Tests all dependencies and GPU availability
"""

import sys
import subprocess

def check_python_version():
    """Check Python version >= 3.10"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor} - Need 3.10+")
        return False

def check_import(module_name, display_name=None):
    """Try to import a module"""
    if display_name is None:
        display_name = module_name

    try:
        __import__(module_name)
        print(f"✓ {display_name} imported successfully")
        return True
    except ImportError as e:
        print(f"✗ {display_name} import failed: {e}")
        return False

def check_torch_cuda():
    """Check PyTorch and CUDA availability"""
    print("\nChecking PyTorch and CUDA...")

    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")

        if torch.cuda.is_available():
            print(f"✓ CUDA available: True")
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")

            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✓ VRAM: {vram_gb:.2f} GB")

            if vram_gb >= 12:
                print(f"✓ Sufficient VRAM for RAG system")
            else:
                print(f"⚠ Warning: {vram_gb:.2f} GB VRAM may be tight")
                print(f"  Recommend 12GB+ for optimal performance")

            return True
        else:
            print("⚠ CUDA not available - will run on CPU (slower)")
            return True

    except ImportError:
        print("✗ PyTorch not installed")
        print("  Install with: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        return False

def check_ollama():
    """Check if Ollama is installed and running"""
    print("\nChecking Ollama...")

    try:
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print(f"✓ Ollama installed: {result.stdout.strip()}")

            # Check for qwen3:4b model
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=5
            )

            if "qwen3:4b" in result.stdout:
                print("✓ qwen3:4b model found")
            else:
                print("⚠ qwen3:4b model not found")
                print("  Pull with: ollama pull qwen3:4b")

            return True
        else:
            print("✗ Ollama command failed")
            return False

    except FileNotFoundError:
        print("✗ Ollama not found in PATH")
        print("  Install from: https://ollama.com/download")
        return False
    except subprocess.TimeoutExpired:
        print("✗ Ollama command timed out")
        return False
    except Exception as e:
        print(f"✗ Error checking Ollama: {e}")
        return False

def check_model_download(model_name, lib_name="transformers"):
    """Check if a model can be accessed from Hugging Face"""
    print(f"\nTrying to access {model_name}...")

    try:
        if lib_name == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            # Just check if we can init (downloads if needed)
            print(f"  This will download the model if not cached...")
            model = SentenceTransformer(model_name)
            print(f"✓ {model_name} loaded successfully")
            del model
        else:
            from transformers import AutoTokenizer
            # Just check if we can access tokenizer (lighter check)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            print(f"✓ {model_name} accessible")
            del tokenizer

        return True
    except Exception as e:
        print(f"⚠ Could not access {model_name}: {e}")
        print(f"  Will be downloaded on first use")
        return False

def main():
    """Run all verification checks"""
    print("=" * 60)
    print("LOCAL RAG SYSTEM - SETUP VERIFICATION")
    print("=" * 60)

    results = []

    # Python version
    results.append(check_python_version())

    # Core dependencies
    print("\n" + "=" * 60)
    print("Checking Core Dependencies")
    print("=" * 60)

    results.append(check_import("langchain", "LangChain"))
    results.append(check_import("langchain_community", "LangChain Community"))
    results.append(check_import("chromadb", "ChromaDB"))
    results.append(check_import("pypdf", "PyPDF"))
    results.append(check_import("transformers", "Transformers"))
    results.append(check_import("sentence_transformers", "Sentence Transformers"))
    results.append(check_import("rank_bm25", "Rank BM25"))

    # Check PyTorch and CUDA
    print("\n" + "=" * 60)
    print("GPU & Acceleration")
    print("=" * 60)
    results.append(check_torch_cuda())

    # Check Ollama
    print("\n" + "=" * 60)
    print("LLM Backend")
    print("=" * 60)
    results.append(check_ollama())

    # Optional: Check model access (this may download models)
    print("\n" + "=" * 60)
    print("Model Availability (Optional - will download if needed)")
    print("=" * 60)

    # Uncomment these to test model downloads
    # check_model_download("Qwen/Qwen3-Embedding-4B", "sentence_transformers")
    # check_model_download("Qwen/Qwen3-Reranker", "transformers")

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    passed = sum(results)
    total = len(results)

    print(f"\nPassed: {passed}/{total} checks")

    if passed == total:
        print("\n✓✓✓ All checks passed! Ready to build RAG system ✓✓✓")
        return 0
    elif passed >= total - 2:
        print("\n⚠ Most checks passed. Review warnings above.")
        print("  System should work but may have limitations.")
        return 0
    else:
        print("\n✗ Multiple checks failed. Please install missing dependencies.")
        print("\nQuick fix:")
        print("  1. pip install -r requirements.txt")
        print("  2. Install PyTorch with CUDA:")
        print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        print("  3. Install Ollama from https://ollama.com/download")
        print("  4. Pull model: ollama pull qwen3:4b")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
