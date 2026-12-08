"""Run from the project root: python -m scripts.download_data."""

from src.data_loader import download_data

if __name__ == "__main__":
    print(download_data(lambda fraction: print(f"\rDownload {fraction:.0%}", end="", flush=True)))
