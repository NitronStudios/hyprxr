use anyhow::{Context, Result};
use axum_server::tls_rustls::RustlsConfig;
use std::net::IpAddr;
use std::path::Path;
use tracing::info;

pub fn detect_lan_ipv4s() -> Vec<String> {
    let mut ips: Vec<String> = Vec::new();
    if let Ok(ifaces) = local_ip_address::list_afinet_netifas() {
        for (name, ip) in ifaces {
            if let IpAddr::V4(v4) = ip {
                if v4.is_loopback() || v4.is_link_local() {
                    continue;
                }
                if name.starts_with("docker") || name.starts_with("br-") || name.starts_with("veth")
                {
                    continue;
                }
                let s = v4.to_string();
                if !ips.contains(&s) {
                    ips.push(s);
                }
            }
        }
    }
    if ips.is_empty() {
        if let Ok(IpAddr::V4(v4)) = local_ip_address::local_ip() {
            if !v4.is_loopback() {
                ips.push(v4.to_string());
            }
        }
    }
    // Prefer 192.168.x.x / wlan / hotspot addresses first
    ips.sort_by_key(|ip| {
        if ip.starts_with("192.168.") {
            0
        } else if ip.starts_with("10.") {
            1
        } else {
            2
        }
    });
    ips
}

pub async fn load_or_generate_tls(certs_dir: &Path, ips: &[String]) -> Result<RustlsConfig> {
    std::fs::create_dir_all(certs_dir)?;
    let cert_path = certs_dir.join("cert.pem");
    let key_path = certs_dir.join("key.pem");
    let meta_path = certs_dir.join("sans.txt");

    let mut sans = vec!["localhost".to_string(), "127.0.0.1".to_string()];
    for ip in ips {
        if !sans.contains(ip) {
            sans.push(ip.clone());
        }
    }
    let fingerprint = sans.join(",");

    let needs_regen = match std::fs::read_to_string(&meta_path) {
        Ok(existing) => existing.trim() != fingerprint || !cert_path.exists() || !key_path.exists(),
        Err(_) => true,
    };

    if needs_regen {
        info!("Generating self-signed TLS certificate for SANs: {}", fingerprint);
        let certified = rcgen::generate_simple_self_signed(sans)
            .context("failed to generate self-signed TLS cert")?;
        std::fs::write(&cert_path, certified.cert.pem())?;
        std::fs::write(&key_path, certified.signing_key.serialize_pem())?;
        std::fs::write(&meta_path, format!("{fingerprint}\n"))?;
    } else {
        info!("Reusing TLS certificate for SANs: {}", fingerprint);
    }

    let cfg = RustlsConfig::from_pem_file(&cert_path, &key_path)
        .await
        .context("failed to load rustls config")?;
    Ok(cfg)
}
