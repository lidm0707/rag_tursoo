pub mod config;
pub mod infra;
use anyhow::Result;
pub use config::*;
pub use infra::*;

use crate::infra::{
    ai_token::{AiToken, TriatAIToken},
    db_turso::{TraitTuroDb, TursoDb},
};

#[tokio::main]
async fn main() -> Result<()> {
    let config = AppConfig::new().await?;
    let mut db_turso = TursoDb::new(&config.conn);
    db_turso.setup_vector_db().await?;
    let ai = AiToken::new(&config.model, &config.tokenizer, &config.device);
    let examples = vec![
        "Hello world!",
        "Good morning everyone",
        "This is a test sentence for BERT processing.",
        "Machine learning is fascinating",
        "Goodbye and farewell",
        "See you later",
        "Artificial intelligence",
        "Natural language processing",
        "092-222-2221",
    ];

    for example in examples {
        let embedding = ai.process_text(example).await?;
        db_turso.store_embedding(example, &embedding).await?;
    }
    // 7) Search for similar documents
    println!("\n🔍 Searching for similar documents to 'helloworld':");
    let huaman_embedding = ai.process_text(&"human").await?;
    let results = db_turso.search_similar(&huaman_embedding, 3).await?;
    for (text, distance) in results {
        println!("   {:.4} - {}", distance, text);
    }

    Ok(())
}
