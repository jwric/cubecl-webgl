//! Writes generated shaders to a directory, so that they can be tested with other compilers.

use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use crate::compiler::{PhasedKernel, ShaderSource};

/// Environment variable with the output directory. Nothing is written if it isn't set.
const DIRECTORY_VARIABLE: &str = "CUBECL_WEBGL_DUMP_GLSL";
/// Table with one line per kernel program. The columns are the kernel's name, its hash, its number
/// of pieces, the index of the program's piece, the program's name and its size in bytes.
const TABLE_FILE: &str = "programs.tsv";

/// Writes each program to `<name>-<hash>.vert` and `<name>-<hash>.frag`. Programs of kernels also
/// get a line in `programs.tsv`.
///
/// # Guarantees
///
/// - A program has the same name in every run of a build.
/// - A failed write is logged and otherwise ignored.
#[derive(Debug, Clone)]
pub struct ShaderWriter {
    directory: Option<PathBuf>,
}

impl ShaderWriter {
    /// Creates a writer for the directory in `CUBECL_WEBGL_DUMP_GLSL`.
    pub fn from_environment() -> Self {
        Self {
            directory: std::env::var_os(DIRECTORY_VARIABLE).map(PathBuf::from),
        }
    }

    /// Writes `source`, a program of the piece with index `piece` of `kernel`.
    pub fn write(&self, kernel: &PhasedKernel, piece: usize, source: &ShaderSource) {
        self.write_files(&kernel.pieces[piece].name, source, |directory, name| {
            write_line(directory, kernel, piece, name, source)
        });
    }

    /// Writes `source`, a program that is shared by all kernels, under the name `name`.
    pub fn write_shared(&self, name: &str, source: &ShaderSource) {
        self.write_files(name, source, |_, _| Ok(()));
    }
}

impl ShaderWriter {
    /// Writes the two files of `source`, then calls `then` with the directory and the file name
    /// without extension.
    fn write_files(
        &self,
        name: &str,
        source: &ShaderSource,
        then: impl FnOnce(&Path, &str) -> io::Result<()>,
    ) {
        log::trace!("cubecl-webgl: a program of {name}\n{}", source.fragment);
        let Some(directory) = &self.directory else {
            return;
        };
        let name = format!(
            "{}-{:016x}",
            plain(name),
            fnv_hash(&[&source.vertex, &source.fragment])
        );
        let written = fs::create_dir_all(directory)
            .and_then(|()| fs::write(directory.join(format!("{name}.vert")), &source.vertex))
            .and_then(|()| fs::write(directory.join(format!("{name}.frag")), &source.fragment))
            .and_then(|()| then(directory, &name));
        if let Err(error) = written {
            log::warn!(
                "cubecl-webgl: {} was not written: {error}",
                directory.display()
            );
        }
    }
}

/// Replaces every character of `name` that isn't an ASCII letter, digit or underscore.
fn plain(name: &str) -> String {
    let is_plain = |letter: char| letter.is_ascii_alphanumeric() || letter == '_';
    name.replace(|letter| !is_plain(letter), "_")
}

/// Appends the line of the program `name` to the table in `directory`.
fn write_line(
    directory: &Path,
    kernel: &PhasedKernel,
    piece: usize,
    name: &str,
    source: &ShaderSource,
) -> io::Result<()> {
    let table = directory.join(TABLE_FILE);
    let mut table = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(table)?;
    let line = format!(
        "{}\t{:016x}\t{}\t{piece}\t{name}\t{}\n",
        plain(&kernel.name),
        fnv_hash(&[&kernel.to_string()]),
        kernel.pieces.len(),
        byte_count(source),
    );
    table.write_all(line.as_bytes())
}

fn byte_count(source: &ShaderSource) -> usize {
    source.vertex.len() + source.fragment.len()
}

/// Returns the FNV-1a hash of the concatenated `texts`.
fn fnv_hash(texts: &[&str]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let bytes = texts.iter().flat_map(|text| text.bytes());
    bytes.fold(OFFSET, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(PRIME)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hash_is_of_the_texts_together() {
        assert_eq!(fnv_hash(&["ab", "c"]), fnv_hash(&["abc"]));
        assert_ne!(fnv_hash(&["abc"]), fnv_hash(&["abd"]));
    }
}
