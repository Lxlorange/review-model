import logging
import os
from pathlib import Path


logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    logger.debug("python-dotenv 未安装，跳过 .env 配置加载")


class Settings:
    def __init__(self):
        # AI
        self.api_base_url = os.environ.get("API_BASE_URL")
        self.api_keys = [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]
        self.model_name = os.environ.get("MODEL_NAME")

        # External API auth
        external_keys = os.environ.get("EXTERNAL_API_KEYS", "")
        self.external_api_keys = [k.strip() for k in external_keys.split(",") if k.strip()]

        # Dynamic evaluation (OpenAI compatible) API auth
        dynamic_keys = os.environ.get("DYNAMIC_API_KEYS", "")
        self.dynamic_api_keys = [k.strip() for k in dynamic_keys.split(",") if k.strip()]

        # Data
        self.data_dir = Path(os.environ.get("DATA_DIR", "/var/data/reviewagent"))

        # Server
        self.host = os.environ.get("HOST", "0.0.0.0")
        try:
            self.port = int(os.environ.get("PORT", "5001"))
        except ValueError:
            self.port = 5001

        # Review
        try:
            self.default_num_runs = int(os.environ.get("DEFAULT_NUM_RUNS", "2"))
        except ValueError:
            self.default_num_runs = 2
        self.default_num_runs = max(1, min(5, self.default_num_runs))

        # External API content limit (chars), configurable via MAX_CONTENT_CHARS
        try:
            self.max_content_chars = int(os.environ.get("MAX_CONTENT_CHARS", "500000"))
        except ValueError:
            self.max_content_chars = 500000
        self.max_content_chars = max(1, self.max_content_chars)

        # External API upload file size limit (MB), configurable via MAX_UPLOAD_MB
        try:
            self.max_upload_mb = int(os.environ.get("MAX_UPLOAD_MB", "20"))
        except ValueError:
            self.max_upload_mb = 20
        self.max_upload_mb = max(1, self.max_upload_mb)

        # Parallel/测试 review 转发目标：配置后，5001 收到的审查任务会同步转发一份给该地址
        # 为空则不转发。换端口/换服务器只需改环境变量，无需改代码。
        # 支持逗号分隔多个目标（如 15001 + 25001 并行对跑）：http://127.0.0.1:15001,http://127.0.0.1:25001
        self.forward_target = os.environ.get("FORWARD_TARGET_URL", "").strip().rstrip("/")
        self.forward_targets = [t.strip().rstrip("/") for t in self.forward_target.split(",") if t.strip()]
        # 转发时是否同步附带原始文件（location_file），默认开
        self.forward_num_runs = os.environ.get("FORWARD_NUM_RUNS", "")  # 空=使用上游传入的 num_runs


settings = Settings()
