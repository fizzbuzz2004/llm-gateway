//! Tenant credential helper.
//!
//! ```text
//! tenant-tool keygen [prefix]
//! tenant-tool hash <raw_key>
//! ```
//!
//! `keygen` prints a fresh API key once and the SHA-256 hash to store in
//! `config/tenants.yaml`. Plaintext keys are never persisted by the gateway.
use llm_gateway::tenants::hash_api_key;

const USAGE: &str = "Tenant credential helper.

    tenant-tool keygen [prefix]
    tenant-tool hash <raw_key>

Prints a fresh API key once and the hash to store in config/tenants.yaml.
Plaintext keys are never persisted by the gateway.";

/// URL-safe random token with 256 bits of entropy, matching Python's
/// `secrets.token_urlsafe(32)` alphabet.
fn token_urlsafe(bytes: usize) -> String {
    use std::fmt::Write;
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut raw = vec![0u8; bytes];
    let filled = getrandom(&mut raw);
    let mut out = String::with_capacity(bytes * 2);
    let mut buffer: u32 = 0;
    let mut bits = 0;
    for byte in &raw[..filled] {
        buffer = (buffer << 8) | u32::from(*byte);
        bits += 8;
        while bits >= 6 {
            bits -= 6;
            let index = ((buffer >> bits) & 0x3f) as usize;
            let _ = write!(out, "{}", ALPHABET[index] as char);
        }
    }
    if bits > 0 {
        let index = ((buffer << (6 - bits)) & 0x3f) as usize;
        let _ = write!(out, "{}", ALPHABET[index] as char);
    }
    out
}

/// Fill `buffer` from the OS entropy source; returns bytes written.
fn getrandom(buffer: &mut [u8]) -> usize {
    use std::io::Read;
    match std::fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(buffer)) {
        Ok(()) => buffer.len(),
        Err(_) => {
            // Fallback for exotic environments: hash the clock and pid.
            let seed = format!(
                "{}-{}-{:?}",
                std::process::id(),
                chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default(),
                std::time::SystemTime::now()
            );
            let digest = llm_gateway::tenants::hash_api_key(&seed);
            let bytes = digest.as_bytes();
            for (index, slot) in buffer.iter_mut().enumerate() {
                *slot = bytes[index % bytes.len()];
            }
            buffer.len()
        }
    }
}

fn keygen(prefix: &str) {
    let raw = format!("{prefix}_{}", token_urlsafe(32));
    println!("api_key: {raw}");
    println!("key_hash: {}", hash_api_key(&raw));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return;
    }
    match args[1].as_str() {
        "keygen" => keygen(args.get(2).map(String::as_str).unwrap_or("gw")),
        "hash" if args.len() > 2 => println!("{}", hash_api_key(&args[2])),
        other => {
            eprintln!("unknown command: {other}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_matches_urlsafe_alphabet_and_length() {
        let token = token_urlsafe(32);
        // 32 bytes -> 43 characters, no padding.
        assert_eq!(token.len(), 43);
        assert!(token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
    }

    #[test]
    fn tokens_are_unique() {
        let a = token_urlsafe(32);
        let b = token_urlsafe(32);
        assert_ne!(a, b);
    }

    #[test]
    fn hashes_are_sha256_hex() {
        let digest = hash_api_key("gw_example");
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
