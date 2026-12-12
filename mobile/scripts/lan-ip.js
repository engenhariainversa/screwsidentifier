#!/usr/bin/env node
// Imprime o IPv4 da rede local deste computador (o que roda o backend do modelo).
// Usado pelos scripts do package.json para preencher EXPO_PUBLIC_API_URL no bundle.
const os = require('os');

const PREFERRED = ['en0', 'en1', 'eth0', 'wlan0', 'Wi-Fi', 'Ethernet'];
const IGNORED = /^(lo|docker|br-|veth|utun|bridge|vmnet|vboxnet|llw|awdl|anpi|ap\d)/;

const candidates = Object.entries(os.networkInterfaces())
  .filter(([name]) => !IGNORED.test(name))
  .flatMap(([name, addrs]) =>
    (addrs || [])
      .filter((a) => a.family === 'IPv4' && !a.internal && !a.address.startsWith('169.254.'))
      .map((a) => ({ name, address: a.address })),
  )
  .sort((a, b) => rank(a.name) - rank(b.name));

function rank(name) {
  const i = PREFERRED.indexOf(name);
  return i === -1 ? PREFERRED.length : i;
}

if (!candidates.length) {
  console.error('Nenhum IP de rede local encontrado.');
  process.exit(1);
}
process.stdout.write(candidates[0].address);
