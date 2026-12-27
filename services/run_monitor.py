import uvicorn
from configs.lab6_config import Lab6Config

if __name__ == "__main__":
    cfg = Lab6Config()
    uvicorn.run("services.monitor:monitor_app", host=cfg.monitor_host, port=cfg.monitor_port, reload=False)
