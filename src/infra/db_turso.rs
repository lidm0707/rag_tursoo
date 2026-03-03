use anyhow::Result;
use async_trait::async_trait;
use turso::Connection;

#[async_trait]
pub trait TraitTuroDb {
    async fn setup_vector_db(&mut self) -> Result<()>;
    async fn store_embedding(&self, text: &str, embedding: &[f32]) -> Result<i64>;
    async fn search_similar(
        &self,
        query_embedding: &[f32],
        limit: i32,
    ) -> Result<Vec<(String, f64)>>;
}

pub struct TursoDb<'tur> {
    pub conn: &'tur Connection,
}

impl<'tur> TursoDb<'tur> {
    pub fn new(conn: &'tur Connection) -> TursoDb<'tur> {
        Self { conn }
    }
}

#[async_trait]
impl<'tur> TraitTuroDb for TursoDb<'tur> {
    async fn setup_vector_db(&mut self) -> Result<()> {
        // Initialize sqlite-vec extension

        // Create vector table
        self.conn
            .execute(
                "CREATE TABLE IF NOT EXISTS documents  (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL,
                    embedding F32_BLOB(384)
                )",
                (),
            )
            .await?;

        // Create vector index
        // self.conn
        //     .execute(
        //         "CREATE INDEX documents_idx ON documents (
        //             libsql_vector_idx(embedding, 'metric=cosine')
        //         )",
        //         (),
        //     )
        //     .await?;

        Ok(())
    }
    async fn store_embedding(&self, text: &str, embedding: &[f32]) -> Result<i64> {
        let embedding_json = serde_json::to_string(&embedding)?;
        self.conn
            .execute(
                "INSERT INTO documents (text, embedding) VALUES (?1, ?2)",
                (text, embedding_json),
            )
            .await?;

        // Get the last inserted row ID
        let mut rows = self.conn.query("SELECT last_insert_rowid()", ()).await?;
        let row = rows.next().await?.unwrap();
        let row_id = row.get::<i64>(0).unwrap();
        Ok(row_id)
    }
    async fn search_similar(
        &self,
        query_embedding: &[f32],
        limit: i32,
    ) -> Result<Vec<(String, f64)>> {
        let query_json = serde_json::to_string(&query_embedding)?;
        let mut rows = self
            .conn
            .query(
                "SELECT text,
                        vector_distance_cos(
                            embedding,
                            vector32(?1)
                        ) as distance
                 FROM documents
                 ORDER BY distance ASC
                 LIMIT ?2",
                (query_json, limit),
            )
            .await?;

        let mut results = Vec::new();
        while let Some(row) = rows.next().await? {
            let text = row.get(0).unwrap_or_default();
            let distance = row.get::<f64>(1).unwrap_or_default();
            results.push((text, distance));
        }

        Ok(results)
    }
}
