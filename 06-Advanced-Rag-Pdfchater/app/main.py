import uvicorn
from dotenv import load_dotenv

from app.server import app


def main():
    load_dotenv()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )


if __name__ == "__main__":
    main()
