use anyhow::Result;
use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::bert::BertModel;
use tokenizers::Tokenizer;
#[async_trait]
pub trait TriatAIToken {
    async fn process_text(&self, text: &str) -> Result<Vec<f32>>;
}

pub struct AiToken<'ai> {
    pub model: &'ai BertModel,
    pub tokenizer: &'ai Tokenizer,
    pub device: &'ai Device,
}

impl<'ai> AiToken<'ai> {
    pub fn new(model: &'ai BertModel, tokenizer: &'ai Tokenizer, device: &'ai Device) -> Self {
        Self {
            model,
            tokenizer,
            device,
        }
    }
}
#[async_trait]
impl<'ai> TriatAIToken for AiToken<'ai> {
    async fn process_text(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("Failed to tokenize: {}", e))?;

        println!("📝 Tokenized '{}':", text);

        // Get only the actual tokens (without padding)
        let tokens = encoding.get_tokens();
        let ids = encoding.get_ids();

        // Find the actual sequence length (exclude [PAD] tokens)
        let mut actual_length = 0;
        for token in tokens {
            if token == "[PAD]" {
                break;
            }
            actual_length += 1;
        }

        let trimmed_ids = &ids[..actual_length];
        let input_ids = Tensor::new(trimmed_ids, self.device)?.unsqueeze(0)?;
        let token_type_ids = Tensor::zeros(input_ids.shape(), DType::U32, self.device)?;

        // Create attention mask (1 for real tokens, 0 for padding)
        let attention_mask = Tensor::ones(input_ids.shape(), DType::U32, self.device)?;

        let output = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;
        //, &token_type_ids, Some(&attention_mask)
        println!("✅ Output shape: {:?}", output.shape());
        println!("🎯 Successfully processed: '{}'", text);
        println!("📊 Actual tokens: {:?}", &tokens[..actual_length]);
        println!("📊 Actual sequence length: {} tokens", actual_length);

        // Extract mean pooling of the last hidden state to get embedding
        // Shape: [batch_size, seq_len, hidden_dim] -> [hidden_dim]
        let last_hidden_state = &output;
        let (_batch_size, _seq_len, _hidden_dim) = last_hidden_state.dims3()?;

        // Simple mean pooling across sequence length
        let summed = last_hidden_state.sum_keepdim(1)?; // [batch_size, 1, hidden_dim]
        let embedding = summed.squeeze(1)?; // [batch_size, hidden_dim]
        let embedding = embedding.squeeze(0)?; // [hidden_dim]
        let embedding_vec = embedding.to_vec1()?;

        println!("🔢 Embedding dimension: {}", embedding_vec.len());
        println!();

        Ok(embedding_vec)
    }
}
