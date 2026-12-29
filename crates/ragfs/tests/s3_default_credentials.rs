//! Without keys in the config, the S3 client signs in the way AWS gives a container its role: short-lived credentials
//! from a local address, fetched again once they expire.
//!
//! A file of its own because it sets process-wide environment variables.
#![cfg(feature = "s3")]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ragfs::core::ConfigValue;
use ragfs::plugins::s3fs::client::S3Client;

const CREDENTIALS_LIFETIME: Duration = Duration::from_secs(1);

/// Serves role credentials on `/role` (a new key each time) and answers everything else as S3, recording the key that
/// signed each S3 request.
fn serve_role_and_s3() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let signed_with = Arc::new(Mutex::new(Vec::new()));
    let recorded = signed_with.clone();

    std::thread::spawn(move || {
        let mut keys_issued = 0;
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0u8; 4096];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut chunk) {
                    Ok(n) if n > 0 => request.extend_from_slice(&chunk[..n]),
                    _ => break,
                }
            }
            let request = String::from_utf8_lossy(&request).to_string();
            let body = if request.starts_with("GET /role") {
                keys_issued += 1;
                let expiration = chrono::Utc::now() + CREDENTIALS_LIFETIME;
                format!(
                    r#"{{"AccessKeyId":"ROLEKEY{}","SecretAccessKey":"secret","Token":"token","Expiration":"{}"}}"#,
                    keys_issued,
                    expiration.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
                )
            } else {
                let key = request
                    .split("Credential=")
                    .nth(1)
                    .and_then(|rest| rest.split('/').next())
                    .unwrap_or("unsigned");
                recorded.lock().unwrap().push(key.to_string());
                "hello".to_string()
            };
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
        }
    });
    (address, signed_with)
}

#[tokio::test]
async fn signs_in_with_the_container_role_and_renews_it() {
    let (address, signed_with) = serve_role_and_s3();
    // Nothing on this machine may answer before the container role does.
    for name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE", "AWS_WEB_IDENTITY_TOKEN_FILE"] {
        std::env::remove_var(name);
    }
    std::env::set_var("AWS_CONFIG_FILE", "/nonexistent");
    std::env::set_var("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent");
    std::env::set_var("AWS_CONTAINER_CREDENTIALS_FULL_URI", format!("{address}/role"));

    let text = |v: &str| ConfigValue::String(v.to_string());
    let client = S3Client::new(&HashMap::from([
        ("bucket".to_string(), text("some-bucket")),
        ("region".to_string(), text("us-east-1")),
        ("endpoint".to_string(), text(&address)),
    ]))
    .await
    .unwrap();

    assert_eq!(client.get_object("a").await.unwrap(), b"hello");
    tokio::time::sleep(CREDENTIALS_LIFETIME * 2).await;
    assert_eq!(client.get_object("a").await.unwrap(), b"hello");

    let keys = signed_with.lock().unwrap().clone();
    assert_eq!(keys.len(), 2, "one signed request per read: {keys:?}");
    assert!(keys.iter().all(|k| k.starts_with("ROLEKEY")), "not signed with the role: {keys:?}");
    assert_ne!(keys[0], keys[1], "expired credentials were used again");
}
