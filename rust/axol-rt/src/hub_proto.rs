//! Wire formats of the Almond CAN Hub rev 2 over Ethernet.
//!
//! Two protocols, both UDP:
//!
//! - **Control** (hub port 20100): one request, one reply, little endian,
//!   packed. `'A' 'H' version op seq(2) bus status` then a payload. The hub
//!   answers to the address and port the request came from.
//! - **Data** (hub port `data_port_base + bus`, 20000 by default): the
//!   cannelloni frame format, version 2. `version=2 op=0 seq count(2, big
//!   endian)` then per frame `can_id(4, big endian, SocketCAN flags in the
//!   top bits) len(1, bit 7 = CAN FD) [flags(1), FD only] data`. RTR frames
//!   carry no data bytes (error frames always do).
//!
//! The source of truth is the hub firmware (`firmware_rev2/src/ctrl.h`,
//! `src/cannelloni.c`) and its host module `tools/hubproto.py`; the tests
//! below pin this encoder to bytes produced by `hubproto.py`.

#![allow(dead_code)] // the full status/op tables document the protocol

/// Control port on the hub.
pub const CTRL_PORT: u16 = 20100;
/// Control protocol version this module speaks (`CTRL_VERSION`).
pub const CTRL_VERSION: u8 = 1;
/// Hardware revision the INFO reply must report.
pub const HW_REVISION: u8 = 2;
/// `bus` of a request that concerns every bus (KEEPALIVE).
pub const BUS_ALL: u8 = 0xFF;
/// Control header length.
pub const HEADER_LEN: usize = 8;

const MAGIC: [u8; 2] = *b"AH";
const REPLY_FLAG: u8 = 0x80;

/// Control operations the bridge uses (`enum ctrl_op`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    Info = 0x01,
    Open = 0x02,
    Close = 0x03,
    Keepalive = 0x04,
    Status = 0x06,
}

impl Op {
    fn from_u8(op: u8) -> Option<Self> {
        Some(match op {
            0x01 => Op::Info,
            0x02 => Op::Open,
            0x03 => Op::Close,
            0x04 => Op::Keepalive,
            0x06 => Op::Status,
            _ => return None,
        })
    }
}

/// Reply status codes (`enum hub_status`).
pub const STATUS_OK: u8 = 0;
pub const STATUS_BAD_BUS: u8 = 1;
pub const STATUS_BUSY: u8 = 2;
pub const STATUS_NOT_OWNER: u8 = 3;
pub const STATUS_BAD_BITRATE: u8 = 4;
pub const STATUS_BAD_PARAM: u8 = 5;
pub const STATUS_NOT_OPEN: u8 = 6;
pub const STATUS_HW: u8 = 7;
pub const STATUS_TIMEOUT: u8 = 8;
pub const STATUS_STORAGE: u8 = 9;

/// The texts `hubproto.STATUS_TEXT` uses, so logs read the same as `hubctl.py`.
pub fn status_text(status: u8) -> &'static str {
    match status {
        STATUS_OK => "ok",
        STATUS_BAD_BUS => "no such bus",
        STATUS_BUSY => "bus is in use by another host or link",
        STATUS_NOT_OWNER => "not the owner of this bus",
        STATUS_BAD_BITRATE => "bit rate not possible",
        STATUS_BAD_PARAM => "bad parameter",
        STATUS_NOT_OPEN => "bus is not open",
        STATUS_HW => "CAN controller fault",
        STATUS_TIMEOUT => "bus did not come up (never idle?)",
        STATUS_STORAGE => "could not store settings",
        _ => "unknown status",
    }
}

/// Encode a control request.
pub fn request(op: Op, seq: u16, bus: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&MAGIC);
    out.push(CTRL_VERSION);
    out.push(op as u8);
    out.extend_from_slice(&seq.to_le_bytes());
    out.push(bus);
    out.push(0);
    out.extend_from_slice(payload);
    out
}

/// A parsed control reply. `version` is the header's version byte: the hub
/// echoes the request header, so a hub speaking another protocol version
/// shows up as `STATUS_BAD_PARAM` rather than as a different version here.
#[derive(Debug, PartialEq, Eq)]
pub struct Reply<'a> {
    pub op: Op,
    pub version: u8,
    pub seq: u16,
    pub bus: u8,
    pub status: u8,
    pub payload: &'a [u8],
}

/// Parse a datagram from the control port; `None` if it is not a reply to
/// an operation this module knows.
pub fn parse_reply(data: &[u8]) -> Option<Reply<'_>> {
    if data.len() < HEADER_LEN || data[..2] != MAGIC || data[3] & REPLY_FLAG == 0 {
        return None;
    }
    Some(Reply {
        op: Op::from_u8(data[3] & !REPLY_FLAG)?,
        version: data[2],
        seq: u16::from_le_bytes([data[4], data[5]]),
        bus: data[6],
        status: data[7],
        payload: &data[HEADER_LEN..],
    })
}

/// OPEN flags (`BUS_FLAG_*`).
const OPEN_FLAG_FD: u8 = 0x01;

/// Payload of OPEN (`struct ctrl_open`). Sample points are left at the hub's
/// defaults (80 % nominal, 75 % at 5 Mbit/s).
#[derive(Clone, Copy, Debug)]
pub struct OpenParams {
    pub fd: bool,
    /// Lease in ms; 0 = the hub's default (1000).
    pub lease_ms: u16,
    pub bitrate: u32,
    /// Only sent with `fd` (zero otherwise, as `hubproto.open_payload`).
    pub data_bitrate: u32,
    /// UDP port on this host the bus's frames are sent to; 0 = `data_port_base + bus`.
    pub host_port: u16,
}

pub const OPEN_LEN: usize = 18;

impl OpenParams {
    pub fn encode(&self) -> [u8; OPEN_LEN] {
        let mut out = [0u8; OPEN_LEN];
        out[0] = if self.fd { OPEN_FLAG_FD } else { 0 };
        out[2..4].copy_from_slice(&self.lease_ms.to_le_bytes());
        out[4..8].copy_from_slice(&self.bitrate.to_le_bytes());
        let data_bitrate = if self.fd { self.data_bitrate } else { 0 };
        out[8..12].copy_from_slice(&data_bitrate.to_le_bytes());
        // 12..14 sample point, 14..16 data sample point: 0 = hub default
        out[16..18].copy_from_slice(&self.host_port.to_le_bytes());
        out
    }
}

/// The part of the INFO reply (`struct ctrl_info`, 46 bytes) the bridge uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    /// BCD, 0x0301 = 3.01.
    pub fw_version: u16,
    pub hw_revision: u8,
    pub num_buses: u8,
    pub uid: [u8; 8],
    pub data_port_base: u16,
}

pub const INFO_LEN: usize = 46;

impl Info {
    pub fn parse(payload: &[u8]) -> Option<Self> {
        if payload.len() < INFO_LEN {
            return None;
        }
        let mut uid = [0u8; 8];
        uid.copy_from_slice(&payload[4..12]);
        Some(Info {
            fw_version: u16::from_le_bytes([payload[0], payload[1]]),
            hw_revision: payload[2],
            num_buses: payload[3],
            uid,
            // fw 0, hw 2, n 3, uid 4, mac 12, ip 18, netmask 22, gateway 26
            data_port_base: u16::from_le_bytes([payload[30], payload[31]]),
        })
    }

    /// Serial number as `hubctl.py` prints it: the unique ID in upper-case hex.
    pub fn serial(&self) -> String {
        self.uid.iter().map(|b| format!("{b:02X}")).collect()
    }

    /// Firmware version as text, `"3.01"` (`hubproto.Info.version_text`).
    pub fn firmware(&self) -> String {
        format!("{:x}.{:02x}", self.fw_version >> 8, self.fw_version & 0xFF)
    }
}

/// Bus states (`enum bus_state`).
pub const BUS_STATE_OPEN: u8 = 2;

/// The part of a bus status (`struct ctrl_bus_status`, 68 bytes) the bridge
/// uses; OPEN, CLOSE and STATUS reply with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusStatus {
    pub state: u8,
    /// Owner link: 0 none, 1 USB, 2 Ethernet.
    pub link: u8,
    pub term_on: bool,
    /// IPv4 address of an Ethernet owner, `a.b.c.d` as `[a, b, c, d]`.
    pub owner_ip: [u8; 4],
    pub owner_port: u16,
    pub lease_ms: u16,
    pub bitrate: u32,
    pub data_bitrate: u32,
}

pub const BUS_STATUS_LEN: usize = 68;

impl BusStatus {
    pub fn parse(payload: &[u8]) -> Option<Self> {
        if payload.len() < BUS_STATUS_LEN {
            return None;
        }
        let u32_at = |i: usize| u32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        let u16_at = |i: usize| u16::from_le_bytes([payload[i], payload[i + 1]]);
        Some(BusStatus {
            state: payload[0],
            link: payload[2],
            term_on: payload[5] != 0,
            // the hub stores the address as a host-order u32, sent little endian
            owner_ip: u32_at(12).to_be_bytes(),
            owner_port: u16_at(16),
            lease_ms: u16_at(18),
            bitrate: u32_at(20),
            data_bitrate: u32_at(24),
        })
    }

    /// Who holds the bus, for log lines: `USB`, `Ethernet 192.168.77.5`.
    pub fn owner_text(&self) -> String {
        match self.link {
            1 => "USB".to_string(),
            2 => {
                let [a, b, c, d] = self.owner_ip;
                format!("Ethernet {a}.{b}.{c}.{d}")
            }
            _ => "nobody".to_string(),
        }
    }
}

// --- cannelloni ------------------------------------------------------------

/// SocketCAN `can_id` flags.
pub const CAN_EFF_FLAG: u32 = 0x8000_0000;
pub const CAN_RTR_FLAG: u32 = 0x4000_0000;
pub const CAN_ERR_FLAG: u32 = 0x2000_0000;

const CNL_VERSION: u8 = 2;
const CNL_OP_DATA: u8 = 0;
const CNL_HEADER_LEN: usize = 5;
const CNL_FD_LEN_FLAG: u8 = 0x80;
const CNL_BRS: u8 = 0x01;
const CNL_ESI: u8 = 0x02;
/// Largest datagram: what the hub's W5500 reads in one go (one Ethernet
/// frame of UDP payload, `W5500_UDP_MAX`). A longer one would be truncated.
pub const CNL_MAX_DATAGRAM: usize = 1472;

/// One CAN or CAN FD frame, SocketCAN style: `id` carries the EFF/RTR/ERR
/// flags in its top bits, `len` is the payload length in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanFrame {
    pub id: u32,
    pub len: u8,
    pub fd: bool,
    pub brs: bool,
    pub esi: bool,
    pub data: [u8; 64],
}

impl CanFrame {
    /// A classic frame with `data` (at most 8 bytes).
    pub fn classic(id: u32, data: &[u8]) -> Self {
        assert!(data.len() <= 8);
        let mut frame = CanFrame {
            id,
            len: data.len() as u8,
            fd: false,
            brs: false,
            esi: false,
            data: [0; 64],
        };
        frame.data[..data.len()].copy_from_slice(data);
        frame
    }

    /// A CAN FD frame with `data` (at most 64 bytes).
    pub fn fd(id: u32, data: &[u8], brs: bool, esi: bool) -> Self {
        assert!(data.len() <= 64);
        let mut frame = CanFrame {
            id,
            len: data.len() as u8,
            fd: true,
            brs,
            esi,
            data: [0; 64],
        };
        frame.data[..data.len()].copy_from_slice(data);
        frame
    }

    pub fn payload(&self) -> &[u8] {
        &self.data[..self.len as usize]
    }

    pub fn is_error(&self) -> bool {
        self.id & CAN_ERR_FLAG != 0
    }

    /// Whether the data bytes travel on the wire: not for remote requests,
    /// always for error frames (whose RTR bit means nothing).
    fn carries_data(&self) -> bool {
        self.id & CAN_RTR_FLAG == 0 || self.is_error()
    }

    fn wire_len(&self) -> usize {
        5 + usize::from(self.fd)
            + if self.carries_data() {
                self.len as usize
            } else {
                0
            }
    }
}

/// Builds one cannelloni data datagram, never longer than [`CNL_MAX_DATAGRAM`].
pub struct CnlWriter {
    buf: [u8; CNL_MAX_DATAGRAM],
    len: usize,
    count: u16,
}

impl CnlWriter {
    pub fn new() -> Self {
        CnlWriter {
            buf: [0; CNL_MAX_DATAGRAM],
            len: CNL_HEADER_LEN,
            count: 0,
        }
    }

    /// Start a new datagram with sequence number `seq`.
    pub fn reset(&mut self, seq: u8) {
        self.buf[0] = CNL_VERSION;
        self.buf[1] = CNL_OP_DATA;
        self.buf[2] = seq;
        self.len = CNL_HEADER_LEN;
        self.count = 0;
    }

    pub fn count(&self) -> u16 {
        self.count
    }

    /// Append a frame; `false` (nothing written) when it does not fit.
    pub fn add(&mut self, frame: &CanFrame) -> bool {
        if self.len + frame.wire_len() > self.buf.len() || self.count == u16::MAX {
            return false;
        }
        let p = &mut self.buf[self.len..];
        p[..4].copy_from_slice(&frame.id.to_be_bytes());
        p[4] = frame.len | if frame.fd { CNL_FD_LEN_FLAG } else { 0 };
        let mut at = 5;
        if frame.fd {
            p[5] = if frame.brs { CNL_BRS } else { 0 } | if frame.esi { CNL_ESI } else { 0 };
            at = 6;
        }
        if frame.carries_data() {
            p[at..at + frame.len as usize].copy_from_slice(frame.payload());
        }
        self.len += frame.wire_len();
        self.count += 1;
        true
    }

    /// The finished datagram.
    pub fn bytes(&mut self) -> &[u8] {
        self.buf[3..5].copy_from_slice(&self.count.to_be_bytes());
        &self.buf[..self.len]
    }
}

/// A frame in a datagram did not parse; the rest of the datagram is dropped.
#[derive(Debug, PartialEq, Eq)]
pub struct Malformed;

/// Iterates over the frames of one cannelloni data datagram.
pub struct CnlReader<'a> {
    pub seq: u8,
    rest: &'a [u8],
    remaining: u16,
}

impl<'a> CnlReader<'a> {
    /// `None` if `packet` is not a version 2 DATA packet.
    pub fn parse(packet: &'a [u8]) -> Option<Self> {
        if packet.len() < CNL_HEADER_LEN || packet[0] != CNL_VERSION || packet[1] != CNL_OP_DATA {
            return None;
        }
        Some(CnlReader {
            seq: packet[2],
            rest: &packet[CNL_HEADER_LEN..],
            remaining: u16::from_be_bytes([packet[3], packet[4]]),
        })
    }

    fn next_frame(&mut self) -> Result<CanFrame, Malformed> {
        let p = self.rest;
        if p.len() < 5 {
            return Err(Malformed);
        }
        let mut id = u32::from_be_bytes([p[0], p[1], p[2], p[3]]);
        let fd = p[4] & CNL_FD_LEN_FLAG != 0;
        let len = p[4] & !CNL_FD_LEN_FLAG;
        if len > if fd { 64 } else { 8 } {
            return Err(Malformed);
        }
        let mut at = 5;
        let (mut brs, mut esi) = (false, false);
        if fd {
            let flags = *p.get(5).ok_or(Malformed)?;
            brs = flags & CNL_BRS != 0;
            esi = flags & CNL_ESI != 0;
            id &= !CAN_RTR_FLAG; // there are no remote frames in CAN FD
            at = 6;
        }
        let mut frame = CanFrame {
            id,
            len,
            fd,
            brs,
            esi,
            data: [0; 64],
        };
        if frame.carries_data() {
            let data = p.get(at..at + len as usize).ok_or(Malformed)?;
            frame.data[..len as usize].copy_from_slice(data);
            at += len as usize;
        }
        self.rest = &p[at..];
        Ok(frame)
    }
}

impl Iterator for CnlReader<'_> {
    type Item = Result<CanFrame, Malformed>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        match self.next_frame() {
            Ok(frame) => {
                self.remaining -= 1;
                Some(Ok(frame))
            }
            Err(err) => {
                self.remaining = 0;
                Some(Err(err))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! Golden bytes from the firmware's `tools/hubproto.py`
    //! (circuits-py `designs/almond_can_hub/firmware_rev2`), e.g.
    //! `hp.request(hp.OP_OPEN, 7, 3, hp.open_payload(bitrate=1_000_000,
    //! lease_ms=1000, host_port=21003)).hex()`.
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn frames(packet: &[u8]) -> (u8, Vec<CanFrame>) {
        let reader = CnlReader::parse(packet).expect("a cannelloni data packet");
        let seq = reader.seq;
        (seq, reader.map(|f| f.expect("well-formed")).collect())
    }

    fn pack(seq: u8, frames: &[CanFrame]) -> Vec<u8> {
        let mut w = CnlWriter::new();
        w.reset(seq);
        for f in frames {
            assert!(w.add(f));
        }
        w.bytes().to_vec()
    }

    #[test]
    fn requests_match_hubproto() {
        // hp.request(hp.OP_INFO, 0x1234)
        assert_eq!(request(Op::Info, 0x1234, 0, &[]), unhex("4148010134120000"));
        // hp.request(hp.OP_KEEPALIVE, 0xBEEF, hp.BUS_ALL)
        assert_eq!(
            request(Op::Keepalive, 0xBEEF, BUS_ALL, &[]),
            unhex("41480104efbeff00")
        );
        // hp.request(hp.OP_CLOSE, 10, 2)
        assert_eq!(request(Op::Close, 10, 2, &[]), unhex("414801030a000200"));
        // hp.request(hp.OP_STATUS, 11, 1)
        assert_eq!(request(Op::Status, 11, 1, &[]), unhex("414801060b000100"));
    }

    #[test]
    fn open_matches_hubproto() {
        // open_payload(fd=False, bitrate=1_000_000, data_bitrate=5_000_000,
        // lease_ms=1000, host_port=21003): data bit rate zeroed without FD
        let classic = OpenParams {
            fd: false,
            lease_ms: 1000,
            bitrate: 1_000_000,
            data_bitrate: 5_000_000,
            host_port: 21003,
        };
        assert_eq!(
            request(Op::Open, 7, 3, &classic.encode()),
            unhex("41480102070003000000e80340420f0000000000000000000b52")
        );
        // open_payload(fd=True, ..., lease_ms=500, host_port=40000), seq 0x0102, bus 0
        let fd = OpenParams {
            fd: true,
            lease_ms: 500,
            bitrate: 1_000_000,
            data_bitrate: 5_000_000,
            host_port: 40000,
        };
        assert_eq!(
            request(Op::Open, 0x0102, 0, &fd.encode()),
            unhex("41480102020100000100f40140420f00404b4c0000000000409c")
        );
    }

    #[test]
    fn info_reply_parses_like_hubproto() {
        // fw 0x0301, hw 2, 4 buses, uid E6614104035C9A2F, data port base 20000
        let data = unhex(concat!(
            "414801813412000001030204e6614104035c9a2f020000a1b2c3c0a84d02ffffff00",
            "00000000204e040140e201000000010000000000"
        ));
        let reply = parse_reply(&data).unwrap();
        assert_eq!(
            (reply.op, reply.version, reply.seq, reply.bus, reply.status),
            (Op::Info, 1, 0x1234, 0, 0)
        );
        let info = Info::parse(reply.payload).unwrap();
        assert_eq!(info.serial(), "E6614104035C9A2F");
        assert_eq!(info.firmware(), "3.01");
        assert_eq!(
            (info.hw_revision, info.num_buses, info.data_port_base),
            (2, 4, 20000)
        );
        assert!(Info::parse(&reply.payload[..INFO_LEN - 1]).is_none());
    }

    const STATUS_PAYLOAD: &str = concat!(
        "020002000001000000000000014da8c00b52e80340420f0000000000",
        "0100000002000000030000000400000005000000060000000700000008000000090000000a000000"
    );

    #[test]
    fn open_reply_parses_like_hubproto() {
        // state open, Ethernet owner 192.168.77.1:21003, lease 1000, 1 Mbit/s, termination on
        let data = unhex(&format!("4148018207000300{STATUS_PAYLOAD}"));
        let reply = parse_reply(&data).unwrap();
        assert_eq!(
            (reply.op, reply.seq, reply.bus, reply.status),
            (Op::Open, 7, 3, STATUS_OK)
        );
        let st = BusStatus::parse(reply.payload).unwrap();
        assert_eq!(st.state, BUS_STATE_OPEN);
        assert!(st.term_on);
        assert_eq!(st.owner_ip, [192, 168, 77, 1]);
        assert_eq!(
            (st.owner_port, st.lease_ms, st.bitrate, st.data_bitrate),
            (21003, 1000, 1_000_000, 0)
        );
        assert_eq!(st.owner_text(), "Ethernet 192.168.77.1");

        let busy = unhex(&format!("4148018208000102{STATUS_PAYLOAD}"));
        let reply = parse_reply(&busy).unwrap();
        assert_eq!((reply.seq, reply.bus, reply.status), (8, 1, STATUS_BUSY));
        assert_eq!(
            status_text(reply.status),
            "bus is in use by another host or link"
        );
    }

    #[test]
    fn keepalive_reply_carries_the_mask() {
        let data = unhex("41480184efbeff0009");
        let reply = parse_reply(&data).unwrap();
        assert_eq!(
            (reply.op, reply.seq, reply.bus),
            (Op::Keepalive, 0xBEEF, BUS_ALL)
        );
        assert_eq!(reply.payload, &[0b1001]);
    }

    #[test]
    fn requests_and_foreign_datagrams_are_not_replies() {
        assert!(parse_reply(&request(Op::Info, 1, 0, &[])).is_none());
        assert!(parse_reply(&unhex("4149018134120000")).is_none()); // bad magic
        assert!(parse_reply(&unhex("41480181341200")).is_none()); // short
        assert!(parse_reply(&unhex("41480188341200000000")).is_none()); // REBOOT: not ours
        assert!(parse_reply(&unhex("0200050001000007ff080800332300000000")).is_none());
    }

    #[test]
    fn classic_frame_matches_hubproto() {
        // cannelloni_pack([CanFrame(0x7FF, 0800332300000000)], seq=5): a Damiao register read
        let golden = unhex("0200050001000007ff080800332300000000");
        let frame = CanFrame::classic(0x7FF, &unhex("0800332300000000"));
        assert_eq!(pack(5, &[frame]), golden);
        assert_eq!(frames(&golden), (5, vec![frame]));
    }

    #[test]
    fn extended_and_remote_frames_match_hubproto() {
        // [CanFrame(EFF|0x1ABCDE12, 0102), CanFrame(RTR|0x123, 4 bytes)], seq=255:
        // the remote request keeps its length but sends no data
        let golden = unhex("0200ff00029abcde120201024000012304");
        let ext = CanFrame::classic(CAN_EFF_FLAG | 0x1ABC_DE12, &[1, 2]);
        let rtr = CanFrame::classic(CAN_RTR_FLAG | 0x123, &[0; 4]);
        assert_eq!(pack(255, &[ext, rtr]), golden);
        assert_eq!(frames(&golden), (255, vec![ext, rtr]));
    }

    #[test]
    fn fd_frames_match_hubproto() {
        // 64 bytes BRS+ESI, extended 12 bytes no BRS, 1 byte BRS; seq=1
        let golden = unhex(concat!(
            "020001000300000123c003000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
            "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f",
            "800004568c00000102030405060708090a0b000000188101aa"
        ));
        let data: Vec<u8> = (0..64).collect();
        let sent = [
            CanFrame::fd(0x123, &data, true, true),
            CanFrame::fd(CAN_EFF_FLAG | 0x456, &data[..12], false, false),
            CanFrame::fd(0x18, &[0xAA], true, false),
        ];
        assert_eq!(pack(1, &sent), golden);
        let (seq, got) = frames(&golden);
        assert_eq!(seq, 1);
        assert_eq!(got, sent);
        assert_eq!(got[0].payload().len(), 64);
        assert!(got[0].brs && got[0].esi && !got[1].brs && !got[1].esi);
    }

    #[test]
    fn error_frames_match_hubproto() {
        // CAN_ERR_FLAG|CAN_ERR_ACK|CAN_ERR_CNT, TEC 8 in byte 6, seq=9
        let golden = unhex("020009000120000220080000000000000800");
        let ack = CanFrame::classic(CAN_ERR_FLAG | 0x20 | 0x200, &[0, 0, 0, 0, 0, 0, 8, 0]);
        assert_eq!(pack(9, &[ack]), golden);
        assert_eq!(frames(&golden), (9, vec![ack]));
        assert!(ack.is_error());
        // an error frame with the RTR bit set still carries its data
        let golden = unhex("020000000160000004080004000000006000");
        let crtl = CanFrame::classic(
            CAN_ERR_FLAG | CAN_RTR_FLAG | 0x4,
            &[0, 4, 0, 0, 0, 0, 96, 0],
        );
        assert_eq!(pack(0, &[crtl]), golden);
        assert_eq!(frames(&golden), (0, vec![crtl]));
    }

    #[test]
    fn empty_payload_matches_hubproto() {
        let golden = unhex("02000300010000010000");
        let frame = CanFrame::classic(0x100, &[]);
        assert_eq!(pack(3, &[frame]), golden);
        assert_eq!(frames(&golden), (3, vec![frame]));
    }

    #[test]
    fn writer_stops_at_one_datagram() {
        // 64-byte FD frames are 70 bytes on the wire: 21 fit after the header.
        let frame = CanFrame::fd(0x200, &[0x55; 64], true, false);
        let mut w = CnlWriter::new();
        w.reset(0);
        let mut n = 0;
        while w.add(&frame) {
            n += 1;
        }
        assert_eq!(n, (CNL_MAX_DATAGRAM - 5) / 70);
        let bytes = w.bytes().to_vec();
        assert!(bytes.len() <= CNL_MAX_DATAGRAM);
        assert_eq!(frames(&bytes).1.len(), n);
        // reset starts over
        w.reset(1);
        assert_eq!(w.count(), 0);
        assert_eq!(w.bytes(), &[2, 0, 1, 0, 0]);
    }

    #[test]
    fn malformed_packets_are_refused() {
        assert!(CnlReader::parse(&unhex("0300050001")).is_none()); // version 3
        assert!(CnlReader::parse(&unhex("0201050001")).is_none()); // not DATA
        assert!(CnlReader::parse(&unhex("02000500")).is_none()); // short header
                                                                 // count says 2, one frame present
        let packet = unhex("0200050002000007ff0101");
        let mut r = CnlReader::parse(&packet).unwrap();
        assert!(r.next().unwrap().is_ok());
        assert_eq!(r.next(), Some(Err(Malformed)));
        assert_eq!(r.next(), None);
        // classic frame claiming 9 bytes
        let packet = unhex("0200050001000007ff09000000000000000000");
        let mut r = CnlReader::parse(&packet).unwrap();
        assert_eq!(r.next(), Some(Err(Malformed)));
        // truncated data
        let packet = unhex("0200050001000007ff080102");
        let mut r = CnlReader::parse(&packet).unwrap();
        assert_eq!(r.next(), Some(Err(Malformed)));
    }

    #[test]
    fn fd_frames_never_come_back_as_remote_requests() {
        // the firmware clears RTR on FD frames; so does the reader
        let packet = unhex("0200000001400001238101aa");
        let (_, got) = frames(&packet);
        assert_eq!(got[0].id, 0x123);
        assert_eq!(got[0].payload(), &[0xAA]);
    }
}
