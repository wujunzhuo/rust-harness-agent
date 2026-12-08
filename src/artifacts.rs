//! Session-scoped storage for externalized tool results.
//!
//! Large tool outputs are written under the session's temporary working
//! directory and the model is given a short preview plus a reference id. The
//! built-in `tool_result_get` tool reads the full text back by reference, so
//! context is bounded without losing data. Files live under
//! `<workdir>/.harness/tool-results/<ref>.txt` and disappear with the session
//! temp dir.

use std::path::{Path, PathBuf};

use tokio::fs;

/// Directory (relative to the session workdir) holding externalized results.
pub const TOOL_RESULT_DIR: &str = ".harness/tool-results";

/// Longest accepted reference id.
const MAX_REF_LEN: usize = 64;

/// A newly generated, unguessable reference id.
pub fn new_ref() -> String {
    uuid::Uuid::now_v7().simple().to_string()
}

/// Reference ids are opaque but restricted to a conservative charset so they
/// can never escape the artifact directory.
pub fn valid_ref(reference: &str) -> bool {
    !reference.is_empty()
        && reference.len() <= MAX_REF_LEN
        && reference
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Path of one externalized result, or `None` for an invalid reference.
pub fn path(workdir: &Path, reference: &str) -> Option<PathBuf> {
    valid_ref(reference).then(|| {
        workdir
            .join(TOOL_RESULT_DIR)
            .join(format!("{reference}.txt"))
    })
}

/// Persist `text` under `reference`. Returns the file path.
pub async fn store(workdir: &Path, reference: &str, text: &str) -> std::io::Result<PathBuf> {
    let path = path(workdir, reference)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid ref"))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).await?;
    }
    fs::write(&path, text).await?;
    Ok(path)
}

/// Slice of a stored result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    pub text: String,
    /// Total characters in the stored result.
    pub total_chars: usize,
    /// Character offset of this slice.
    pub offset: usize,
    /// Offset to request next, or `None` when the end was reached.
    pub next_offset: Option<usize>,
}

/// Read a character range from a stored result.
///
/// Offsets are in Unicode scalar values (characters), not bytes, so a model
/// can page through text without splitting multi-byte characters.
pub async fn load_slice(
    workdir: &Path,
    reference: &str,
    offset: usize,
    limit: usize,
) -> Result<Slice, String> {
    let path =
        path(workdir, reference).ok_or_else(|| format!("invalid tool result ref '{reference}'"))?;
    let text = fs::read_to_string(&path)
        .await
        .map_err(|err| format!("cannot read tool result ref '{reference}': {err}"))?;
    let total_chars = text.chars().count();
    let offset = offset.min(total_chars);
    let limit = limit.max(1);
    let slice: String = text.chars().skip(offset).take(limit).collect();
    let consumed = slice.chars().count();
    let next_offset = (offset + consumed < total_chars).then_some(offset + consumed);
    Ok(Slice {
        text: slice,
        total_chars,
        offset,
        next_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workdir() -> tempfile::TempDir {
        tempfile::tempdir().expect("temp dir")
    }

    #[tokio::test]
    async fn store_and_page_round_trip() {
        let dir = workdir();
        let reference = new_ref();
        store(dir.path(), &reference, "abcdefghij")
            .await
            .expect("store");

        let first = load_slice(dir.path(), &reference, 0, 4).await.unwrap();
        assert_eq!(first.text, "abcd");
        assert_eq!(first.total_chars, 10);
        assert_eq!(first.next_offset, Some(4));

        let second = load_slice(dir.path(), &reference, 8, 100).await.unwrap();
        assert_eq!(second.text, "ij");
        assert_eq!(second.next_offset, None);
    }

    #[tokio::test]
    async fn multi_byte_characters_are_not_split() {
        let dir = workdir();
        let reference = new_ref();
        store(dir.path(), &reference, "你好世界").await.unwrap();
        let slice = load_slice(dir.path(), &reference, 1, 2).await.unwrap();
        assert_eq!(slice.text, "好世");
    }

    #[test]
    fn invalid_refs_cannot_escape_the_directory() {
        assert!(valid_ref("abc-123_XYZ"));
        assert!(!valid_ref(""));
        assert!(!valid_ref("../etc/passwd"));
        assert!(!valid_ref("a/b"));
        assert!(!valid_ref("a.txt"));
        assert!(!valid_ref(&"a".repeat(MAX_REF_LEN + 1)));
        assert!(path(Path::new("/work"), "../x").is_none());
    }

    #[tokio::test]
    async fn missing_ref_is_an_error() {
        let dir = workdir();
        let err = load_slice(dir.path(), "doesnotexist", 0, 10)
            .await
            .unwrap_err();
        assert!(err.contains("cannot read"), "{err}");
    }
}
