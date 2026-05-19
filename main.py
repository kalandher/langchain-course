import os
from dotenv import load_dotenv


load_dotenv()

def main():
    print("Hello from langchain-course!")
    print("Your OPEN_API_KEY is:", os.getenv("OPEN_API_KEY"))


if __name__ == "__main__":
    main()
