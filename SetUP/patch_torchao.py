import os

def patch_torchao_utils():
    try:
        import torchao.utils
    except ImportError:
        print("torchao is not installed. Please install requirements first.")
        return

    filepath = torchao.utils.__file__
    
    if not os.path.exists(filepath):
        print(f"Could not find torchao/utils.py at {filepath}")
        return
        
    print(f"Patching {filepath} to fix PyTorch 2.6.0 compatibility...")
    with open(filepath, 'r') as f:
        content = f.read()
        
    old_code = '''def register_as_pytree_constant(cls):
    """Decorator to register a class as a pytree constant for dynamo non-strict trace mode."""
    torch.utils._pytree.register_constant(cls)
    return cls'''
    
    new_code = '''def register_as_pytree_constant(cls):
    """Decorator to register a class as a pytree constant for dynamo non-strict trace mode."""
    if hasattr(torch.utils._pytree, "register_constant"):
        torch.utils._pytree.register_constant(cls)
    return cls'''
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        with open(filepath, 'w') as f:
            f.write(content)
        print("Successfully patched torchao/utils.py!")
    elif new_code in content:
        print("torchao/utils.py is already patched.")
    else:
        print("Could not find the target code to patch in torchao/utils.py. It might have been updated by the maintainers.")

if __name__ == "__main__":
    patch_torchao_utils()
