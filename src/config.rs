use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use hf_hub::api::tokio::Api;
use hf_hub::{Repo, RepoType};
use std::path::PathBuf;
use tokenizers::Tokenizer;
use turso::{Builder, Connection};

pub struct AppConfig {
    pub conn: Connection,
    pub model_dir: PathBuf,
    pub device: Device,
    pub model: BertModel,
    pub tokenizer: Tokenizer,
}

impl AppConfig {
    pub async fn new() -> Result<Self> {
        let db_path = "db/turso.db".to_string();

        // // Remove existing database file if it exists
        // if std::path::Path::new(&db_path).exists() {
        //     fs::remove_file(db_path).await?;
        // }

        let db = Builder::new_local(&db_path).build().await?;
        let conn = db.connect()?;

        let device = Device::Cpu;

        let api = Api::new()?;
        let repo = api.repo(Repo::new(
            "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            RepoType::Model,
        ));
        let config_remote = repo.get("config.json").await?;
        let weights_remote = repo.get("model.safetensors").await?;
        let tokenizer_remote = repo.get("tokenizer.json").await?;

        // 4) save local
        let model_dir = PathBuf::from("models/all-MiniLM-L6-v2");
        std::fs::create_dir_all(&model_dir)?;

        let config_path = model_dir.join("config.json");
        let weights_path = model_dir.join("model.safetensors");
        let tokenizer_path = model_dir.join("tokenizer.json");

        if !config_path.exists() {
            std::fs::copy(config_remote, &config_path)?;
        }
        if !weights_path.exists() {
            std::fs::copy(weights_remote, &weights_path)?;
        }
        if !tokenizer_path.exists() {
            std::fs::copy(tokenizer_remote, &tokenizer_path)?;
        }

        let config: BertConfig = serde_json::from_slice(&std::fs::read(&config_path)?)?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path.clone()], DType::F32, &device)?
        };

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        let model = BertModel::load(vb, &config)?;
        println!("✅ Model loaded");

        Ok(Self {
            conn,
            model_dir,
            device,
            model,
            tokenizer,
        })
    }
}
