//! 1D-CNN inference with tract (pure Rust ONNX runtime).

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use tract_onnx::prelude::*;

use crate::flows::{Matrix, SEQ_LEN};

pub const DEFAULT_CATEGORIES: [&str; 6] = ["email", "chat", "streaming", "file_transfer", "voip", "p2p"];

#[derive(Clone, Debug)]
pub struct Prediction {
    pub probs: Vec<f32>,
    pub vpn_prob: f32,
}

impl Prediction {
    pub fn top(&self) -> (usize, f32) {
        self.probs
            .iter()
            .copied()
            .enumerate()
            .fold((0, f32::MIN), |best, (i, p)| if p > best.1 { (i, p) } else { best })
    }
}

#[derive(Deserialize)]
struct ModelMeta {
    categories: Vec<String>,
}

pub struct Classifier {
    plan: TypedRunnableModel<TypedModel>,
    pub categories: Vec<String>,
    pub path: String,
}

impl Classifier {
    /// Load `cnn.onnx`; category names come from `cnn.json` next to it if present.
    pub fn load(path: &Path) -> Result<Self> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("reading {}", path.display()))?
            .with_input_fact(0, f32::fact([1, SEQ_LEN, 3]).into())?
            .into_optimized()?
            .into_runnable()?;
        let categories = std::fs::read_to_string(path.with_extension("json"))
            .ok()
            .and_then(|s| serde_json::from_str::<ModelMeta>(&s).ok())
            .map(|m| m.categories)
            .unwrap_or_else(|| DEFAULT_CATEGORIES.iter().map(|s| s.to_string()).collect());
        Ok(Self { plan, categories, path: path.display().to_string() })
    }

    pub fn predict(&self, x: &Matrix) -> Result<Prediction> {
        let flat: Vec<f32> = x.iter().flatten().copied().collect();
        let input = tract_ndarray::Array3::from_shape_vec((1, SEQ_LEN, 3), flat)?;
        let out = self.plan.run(tvec!(Tensor::from(input).into()))?;
        let probs = out[0].to_array_view::<f32>()?.iter().copied().collect();
        let vpn_prob = out[1].to_array_view::<f32>()?.iter().copied().next().unwrap_or(0.0);
        Ok(Prediction { probs, vpn_prob })
    }
}
