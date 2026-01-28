from dotenv import load_dotenv
import os

# Carga variables desde .env en el working directory
load_dotenv()

# Ejemplo de uso
SECRET_KEY = os.getenv("SECRET_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

if __name__ == "__main__":
    print("SECRET_KEY:", SECRET_KEY)
    print("DATABASE_URL:", DATABASE_URL)
