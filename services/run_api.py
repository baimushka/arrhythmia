import uvicorn
from configs.lab6_config import Lab6Config

if __name__ == "__main__":
    cfg = Lab6Config()
    uvicorn.run("services.api:app", host=cfg.host, port=cfg.port, reload=False)
