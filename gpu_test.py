import torch

print("--- PyTorch Environment Check ---")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available:  {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Device Name:     {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version:    {torch.version.cuda}")
    
    # Functional Test: Create tensors and run math on the GPU
    try:
        print("\nRunning test computation...")
        # Create a tensor on the GPU
        x = torch.rand(500, 500).cuda()
        y = torch.rand(500, 500).cuda()
        
        # Perform matrix multiplication
        z = torch.matmul(x, y)
        
        print("✅ Success! Performed tensor operations on GPU.")
        print(f"   Result matches device: {z.device}")
        
    except Exception as e:
        print(f"\n❌ Error during tensor operation: {e}")

else:
    print("\n❌ CUDA is NOT available. You are running on CPU only.")