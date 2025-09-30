import hashlib
def hashing(filename):
    with open(filename, "rb") as f:
        image = f.read()
        first = hashlib.sha256(image).digest()
        second = hashlib.sha256(first).hexdigest()
    return second
if __name__ == "__main__":
    filename = input("Enter the image file path: ").strip()
    Final= hashing(filename)
    print(Final)
