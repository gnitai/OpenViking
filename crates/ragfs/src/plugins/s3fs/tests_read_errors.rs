//! How a failed S3 read is reported: a missing object is `NotFound`, and any
//! other refusal stays an internal error.

use std::collections::HashMap;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::client::S3Client;
use crate::core::{ConfigValue, Error};

/// A client whose S3 answers every request with this status and error code.
async fn client_answered_with(status: &'static str, code: &'static str) -> S3Client {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut request = [0u8; 8192];
            let _ = socket.read(&mut request).await;
            let body = format!("<Error><Code>{code}</Code><Message>{code}</Message></Error>");
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/xml\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
        }
    });

    let text = |v: &str| ConfigValue::String(v.to_string());
    let config = HashMap::from([
        ("bucket".to_string(), text("test")),
        ("endpoint".to_string(), text(&endpoint)),
        ("access_key_id".to_string(), text("test")),
        ("secret_access_key".to_string(), text("test")),
    ]);
    S3Client::new(&config).await.unwrap()
}

#[tokio::test]
async fn test_reading_a_missing_object_is_not_found() {
    let client = client_answered_with("404 Not Found", "NoSuchKey").await;

    let full = client.get_object("dir/.overview.md").await.unwrap_err();
    assert!(matches!(full, Error::NotFound(_)), "got: {full:?}");

    let range = client.get_object_range("dir/.overview.md", 0, 10).await.unwrap_err();
    assert!(matches!(range, Error::NotFound(_)), "got: {range:?}");
}

#[tokio::test]
async fn test_other_read_failures_stay_internal() {
    for (status, code) in [("403 Forbidden", "AccessDenied"), ("404 Not Found", "NoSuchBucket")] {
        let client = client_answered_with(status, code).await;

        let error = client.get_object("dir/.overview.md").await.unwrap_err();
        assert!(matches!(error, Error::Internal(_)), "{code} got: {error:?}");
    }
}
