import re

with open('slurm_logs/train_18229570.out', 'r') as f:
    content = f.read()

print("Searching for loss values in output...")

# Try multiple patterns
patterns = [
    r'loss.*?([0-9]+\.[0-9]+)',  # "loss: 0.1234"
    r'Loss.*?([0-9]+\.[0-9]+)',  # "Loss: 0.1234"
    r'epoch.*?([0-9]+\.[0-9]+)', # "epoch 1: 0.1234"
    r'([0-9]+\.[0-9]+).*loss',   # "0.1234 loss"
]

all_matches = []
for pattern in patterns:
    matches = re.findall(pattern, content, re.IGNORECASE)
    if matches:
        print(f"Pattern '{pattern}' found: {matches[:5]}")
        all_matches.extend(matches)

if all_matches:
    print(f"\nFound {len(all_matches)} potential loss values")
    print("First 10:", all_matches[:10])
    
    # Try to organize them into epochs (assuming 3 epochs)
    if len(all_matches) >= 6:
        print("\n=== Possible Loss Values ===")
        print(f"Epoch 1 Train Loss: ~{all_matches[0]}")
        print(f"Epoch 1 Val Loss:   ~{all_matches[1]}")
        print(f"Epoch 2 Train Loss: ~{all_matches[2]}")
        print(f"Epoch 2 Val Loss:   ~{all_matches[3]}")
        print(f"Epoch 3 Train Loss: ~{all_matches[4]}")
        print(f"Epoch 3 Val Loss:   ~{all_matches[5]}")
else:
    print("\nNo loss values found with simple patterns.")
    print("Let me check the last part of the output:")
    print("-" * 50)
    print(content[-1000:])  # Last 1000 chars
