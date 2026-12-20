#!/usr/bin/env bash
# Run as root on the public VM after installing nginx and Certbot >= 5.4.
set -euo pipefail

public_ip="${1:?Usage: setup-https.sh PUBLIC_IPV4}"
certbot_bin="${CERTBOT_BIN:-/opt/wiki-certbot/bin/certbot}"
python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$public_ip"
acme_root=/var/www/wiki-acme
config=/etc/nginx/conf.d/wiki-voice.conf
cert_dir="/etc/letsencrypt/live/$public_ip"
install -d -m 755 "$acme_root/.well-known/acme-challenge"

if [[ ! -s "$cert_dir/fullchain.pem" ]]; then
    cat > "$config" <<NGINX
server {
    listen 80;
    server_name $public_ip;
    location ^~ /.well-known/acme-challenge/ {
        root $acme_root;
        default_type text/plain;
        try_files \$uri =404;
    }
    location / { return 503; }
}
NGINX
    nginx -t
    systemctl reload nginx
fi
"$certbot_bin" certonly --non-interactive --agree-tos --register-unsafely-without-email \
    --preferred-profile shortlived --webroot -w "$acme_root" \
    --ip-address "$public_ip" --cert-name "$public_ip" --keep-until-expiring \
    --deploy-hook "systemctl reload nginx"

cat > "$config" <<NGINX
map \$http_upgrade \$wiki_connection_upgrade {
    default upgrade;
    '' close;
}

server {
    listen 80;
    server_name $public_ip;
    location ^~ /.well-known/acme-challenge/ {
        root $acme_root;
        default_type text/plain;
        try_files \$uri =404;
    }
    location / { return 301 https://$public_ip\$request_uri; }
}

server {
    listen 443 ssl;
    server_name $public_ip;
    ssl_certificate $cert_dir/fullchain.pem;
    ssl_certificate_key $cert_dir/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    client_max_body_size 2m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host \$http_host;
        proxy_set_header X-Forwarded-Proto https;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection \$wiki_connection_upgrade;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
        proxy_buffering off;
    }
}
NGINX
nginx -t
systemctl reload nginx

cat > /etc/systemd/system/wiki-certbot-renew.service <<SERVICE
[Unit]
Description=Renew Wiki Voice IP certificate
[Service]
Type=oneshot
ExecStart=$certbot_bin renew --quiet
SERVICE

cat > /etc/systemd/system/wiki-certbot-renew.timer <<'TIMER'
[Unit]
Description=Check Wiki Voice certificate renewal twice a day
[Timer]
OnCalendar=*-*-* 00,12:00:00
RandomizedDelaySec=30min
Persistent=true
[Install]
WantedBy=timers.target
TIMER

systemctl daemon-reload
systemctl enable --now wiki-certbot-renew.timer
if systemctl list-unit-files certbot.timer --no-legend | grep -q '^certbot.timer'; then
    systemctl disable --now certbot.timer
fi
printf 'HTTPS configured for https://%s\n' "$public_ip"
