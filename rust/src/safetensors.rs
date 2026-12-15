//! Minimal, dependency-light SafeTensors reader and writer.
//!
//! The implementation follows the public SafeTensors layout: an 8-byte
//! little-endian header length, a padded JSON header, and one contiguous data
//! region. Raw tensor bytes are never reinterpreted on read or write; F32/F16
//! conversions are only performed by explicit helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use half::{bf16, f16};
use serde_json::{Map, Value};

use crate::error::{OpenQuantError, Result};

/// Maximum SafeTensors JSON header size recommended by the format.
pub const MAX_HEADER_BYTES: usize = 100_000_000;

/// Tensor element types supported by the SafeTensors format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    F8E5M2,
    F8E4M3,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl Dtype {
    pub fn parse(name: &str) -> Result<Self> {
        let dtype = match name {
            "BOOL" => Dtype::Bool,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "F8_E5M2" => Dtype::F8E5M2,
            "F8_E4M3" => Dtype::F8E4M3,
            "I16" => Dtype::I16,
            "U16" => Dtype::U16,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "F32" => Dtype::F32,
            "I64" => Dtype::I64,
            "U64" => Dtype::U64,
            "F64" => Dtype::F64,
            other => {
                return Err(OpenQuantError::InvalidFormat(format!(
                    "unsupported SafeTensors dtype '{other}'"
                )));
            }
        };
        Ok(dtype)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::F8E5M2 => "F8_E5M2",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::I16 => "I16",
            Dtype::U16 => "U16",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::I32 => "I32",
            Dtype::U32 => "U32",
            Dtype::F32 => "F32",
            Dtype::I64 => "I64",
            Dtype::U64 => "U64",
            Dtype::F64 => "F64",
        }
    }

    /// Size of one element in bytes.
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E5M2 | Dtype::F8E4M3 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::I64 | Dtype::U64 | Dtype::F64 => 8,
        }
    }

    /// NumPy-style dtype name used in OpenQuant manifests.
    pub fn numpy_name(self) -> &'static str {
        match self {
            Dtype::Bool => "bool",
            Dtype::U8 => "uint8",
            Dtype::I8 => "int8",
            Dtype::F8E5M2 | Dtype::F8E4M3 => "float8",
            Dtype::I16 => "int16",
            Dtype::U16 => "uint16",
            Dtype::F16 => "float16",
            Dtype::BF16 => "bfloat16",
            Dtype::I32 => "int32",
            Dtype::U32 => "uint32",
            Dtype::F32 => "float32",
            Dtype::I64 => "int64",
            Dtype::U64 => "uint64",
            Dtype::F64 => "float64",
        }
    }

    pub fn is_floating(self) -> bool {
        matches!(
            self,
            Dtype::F8E5M2 | Dtype::F8E4M3 | Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64
        )
    }
}

fn invalid_format(message: impl Into<String>) -> OpenQuantError {
    OpenQuantError::InvalidFormat(message.into())
}

fn checked_element_count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| invalid_format("tensor shape product overflows usize"))
}

fn shape_and_byte_len(dtype: Dtype, shape: &[usize]) -> Result<usize> {
    let elements = checked_element_count(shape)?;
    elements
        .checked_mul(dtype.size())
        .ok_or_else(|| invalid_format("tensor byte length overflows usize"))
}

/// One tensor: its declared dtype and shape plus raw little-endian bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn new(dtype: Dtype, shape: Vec<usize>, data: Vec<u8>) -> Result<Self> {
        let tensor = Tensor { dtype, shape, data };
        tensor.validate()?;
        Ok(tensor)
    }

    pub fn validate(&self) -> Result<()> {
        let expected = shape_and_byte_len(self.dtype, &self.shape)?;
        if self.data.len() != expected {
            return Err(invalid_format(format!(
                "tensor data has {} bytes, but {:?} {:?} requires {expected}",
                self.data.len(),
                self.dtype,
                self.shape
            )));
        }
        Ok(())
    }

    pub fn element_count(&self) -> Result<usize> {
        checked_element_count(&self.shape)
    }

    /// Convert F16, BF16, F32, or F64 tensor data to row-major FP32 values.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.validate()?;
        let elements = self.element_count()?;
        let values: Vec<f32> = match self.dtype {
            Dtype::F32 => self
                .data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect(),
            Dtype::F16 => self
                .data
                .chunks_exact(2)
                .map(|chunk| f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32())
                .collect(),
            Dtype::BF16 => self
                .data
                .chunks_exact(2)
                .map(|chunk| {
                    bf16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32()
                })
                .collect(),
            Dtype::F64 => self
                .data
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as f32)
                .collect(),
            other => {
                return Err(invalid_format(format!(
                    "cannot convert tensor dtype {other:?} to float32"
                )));
            }
        };
        debug_assert_eq!(values.len(), elements);
        Ok(values)
    }

    /// Build an F32 or F16 tensor from FP32 values.
    pub fn from_f32(dtype: Dtype, shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let expected = checked_element_count(&shape)?;
        if values.len() != expected {
            return Err(OpenQuantError::InvalidArgument(format!(
                "value buffer has {} elements, shape {shape:?} requires {expected}",
                values.len()
            )));
        }
        match dtype {
            Dtype::F32 => {
                let mut data = Vec::with_capacity(values.len() * 4);
                for value in values {
                    data.extend_from_slice(&value.to_le_bytes());
                }
                Tensor::new(Dtype::F32, shape, data)
            }
            Dtype::F16 => {
                let mut data = Vec::with_capacity(values.len() * 2);
                for value in values {
                    data.extend_from_slice(&f16::from_f32(*value).to_le_bytes());
                }
                Tensor::new(Dtype::F16, shape, data)
            }
            other => Err(OpenQuantError::InvalidArgument(format!(
                "cannot build a {other:?} tensor from float32 values"
            ))),
        }
    }
}

/// A parsed SafeTensors file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SafeTensors {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: Option<BTreeMap<String, String>>,
}

impl SafeTensors {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: String, tensor: Tensor) -> Result<()> {
        if name.is_empty() {
            return Err(invalid_format("tensor names must not be empty"));
        }
        if name == "__metadata__" {
            return Err(invalid_format("'__metadata__' is reserved"));
        }
        tensor.validate()?;
        if self.tensors.contains_key(&name) {
            return Err(invalid_format(format!("duplicate tensor name '{name}'")));
        }
        self.tensors.insert(name, tensor);
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.tensors
            .get(name)
            .ok_or_else(|| invalid_format(format!("missing tensor '{name}'")))?
            .to_f32()
    }

    /// Parse a SafeTensors buffer, validating header structure and offsets.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(invalid_format("SafeTensors file is shorter than 8 bytes"));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let header_len = usize::try_from(header_len)
            .map_err(|_| invalid_format("SafeTensors header length does not fit usize"))?;
        if header_len > MAX_HEADER_BYTES {
            return Err(invalid_format(format!(
                "SafeTensors header length {header_len} exceeds maximum {MAX_HEADER_BYTES}"
            )));
        }
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| invalid_format("SafeTensors header length overflows"))?;
        if data_start > bytes.len() {
            return Err(invalid_format(
                "SafeTensors header length extends beyond the end of the file",
            ));
        }
        let data_region = &bytes[data_start..];
        let header: Value = serde_json::from_slice(&bytes[8..data_start])
            .map_err(|error| invalid_format(format!("invalid SafeTensors JSON header: {error}")))?;
        let object = header
            .as_object()
            .ok_or_else(|| invalid_format("SafeTensors header must be a JSON object"))?;

        let mut parsed = SafeTensors::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (name, value) in object {
            if name == "__metadata__" {
                let metadata = value
                    .as_object()
                    .ok_or_else(|| invalid_format("__metadata__ must be an object"))?;
                let mut map = BTreeMap::new();
                for (key, item) in metadata {
                    let item = item.as_str().ok_or_else(|| {
                        invalid_format(format!("__metadata__ value for '{key}' must be a string"))
                    })?;
                    map.insert(key.clone(), item.to_string());
                }
                parsed.metadata = Some(map);
                continue;
            }
            if name.is_empty() {
                return Err(invalid_format("tensor names must not be empty"));
            }
            let entry = value.as_object().ok_or_else(|| {
                invalid_format(format!("tensor '{name}' header must be an object"))
            })?;
            let dtype_name = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| {
                invalid_format(format!("tensor '{name}' is missing a string dtype"))
            })?;
            let dtype = Dtype::parse(dtype_name)?;
            let shape_values = entry
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    invalid_format(format!("tensor '{name}' is missing a shape array"))
                })?;
            let mut shape = Vec::with_capacity(shape_values.len());
            for dim in shape_values {
                let dim = dim.as_u64().ok_or_else(|| {
                    invalid_format(format!("tensor '{name}' has a non-integer shape"))
                })?;
                shape.push(usize::try_from(dim).map_err(|_| {
                    invalid_format(format!("tensor '{name}' shape overflows usize"))
                })?);
            }
            let offsets = entry
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    invalid_format(format!("tensor '{name}' is missing data_offsets"))
                })?;
            if offsets.len() != 2 {
                return Err(invalid_format(format!(
                    "tensor '{name}' data_offsets must contain two integers"
                )));
            }
            let start = offsets[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    invalid_format(format!("tensor '{name}' has an invalid start offset"))
                })?;
            let end = offsets[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    invalid_format(format!("tensor '{name}' has an invalid end offset"))
                })?;
            if start > end {
                return Err(invalid_format(format!(
                    "tensor '{name}' data_offsets are reversed"
                )));
            }
            let expected_bytes = shape_and_byte_len(dtype, &shape)?;
            if end - start != expected_bytes {
                return Err(invalid_format(format!(
                    "tensor '{name}' spans {} bytes, but dtype {dtype:?} and shape {shape:?} require {expected_bytes}",
                    end - start
                )));
            }
            if end > data_region.len() {
                return Err(invalid_format(format!(
                    "tensor '{name}' data_offsets exceed the data region"
                )));
            }
            parsed.insert(
                name.clone(),
                Tensor {
                    dtype,
                    shape,
                    data: data_region[start..end].to_vec(),
                },
            )?;
            ranges.push((start, end));
        }

        ranges.sort_unstable();
        for window in ranges.windows(2) {
            let (_, previous_end) = window[0];
            let (next_start, _) = window[1];
            if next_start < previous_end {
                return Err(invalid_format("SafeTensors tensor data ranges overlap"));
            }
        }
        Ok(parsed)
    }

    pub fn read_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Serialize tensors in sorted name order with a padded JSON header.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut header = Map::new();
        if let Some(metadata) = &self.metadata {
            let mut meta = Map::new();
            for (key, value) in metadata {
                meta.insert(key.clone(), Value::String(value.clone()));
            }
            header.insert("__metadata__".to_string(), Value::Object(meta));
        }

        let mut offset = 0usize;
        let mut payloads: Vec<&[u8]> = Vec::with_capacity(self.tensors.len());
        for (name, tensor) in &self.tensors {
            if name.is_empty() || name == "__metadata__" {
                return Err(invalid_format(format!("invalid tensor name '{name}'")));
            }
            tensor.validate()?;
            let end = offset
                .checked_add(tensor.data.len())
                .ok_or_else(|| invalid_format("SafeTensors payload size overflows usize"))?;
            let mut entry = Map::new();
            entry.insert(
                "dtype".to_string(),
                Value::String(tensor.dtype.as_str().to_string()),
            );
            entry.insert(
                "shape".to_string(),
                Value::Array(
                    tensor
                        .shape
                        .iter()
                        .map(|&dim| Value::from(dim as u64))
                        .collect(),
                ),
            );
            entry.insert(
                "data_offsets".to_string(),
                Value::Array(vec![Value::from(offset as u64), Value::from(end as u64)]),
            );
            header.insert(name.clone(), Value::Object(entry));
            payloads.push(&tensor.data);
            offset = end;
        }

        let header_bytes = serde_json::to_vec(&Value::Object(header))?;
        if header_bytes.len() > MAX_HEADER_BYTES {
            return Err(invalid_format(format!(
                "serialized SafeTensors header is {} bytes, exceeding maximum {MAX_HEADER_BYTES}",
                header_bytes.len()
            )));
        }
        let padding = (8 - (header_bytes.len() % 8)) % 8;
        let padded_header_len = header_bytes.len() + padding;
        let total_len = 8usize
            .checked_add(padded_header_len)
            .and_then(|value| value.checked_add(offset))
            .ok_or_else(|| invalid_format("SafeTensors file size overflows usize"))?;
        let mut output = Vec::with_capacity(total_len);
        output.extend_from_slice(&(padded_header_len as u64).to_le_bytes());
        output.extend_from_slice(&header_bytes);
        output.extend(std::iter::repeat(b' ').take(padding));
        for payload in payloads {
            output.extend_from_slice(payload);
        }
        Ok(output)
    }

    pub fn write_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_bytes()?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_names_and_sizes_are_consistent() {
        assert_eq!(Dtype::parse("F32").unwrap().as_str(), "F32");
        assert_eq!(Dtype::parse("F16").unwrap().size(), 2);
        assert_eq!(Dtype::parse("I64").unwrap().numpy_name(), "int64");
        assert_eq!(Dtype::parse("BOOL").unwrap().size(), 1);
    }
}
