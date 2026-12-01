//! Exact integer minor-unit arithmetic for AED sub-fils (10^-4) and crypto satoshis (10^-8).

pub const SUBFILS_PER_AED: i64 = 10_000;
pub const SATS_PER_UNIT: i64 = 100_000_000;

/// Formats integer sub-fils (10^-4 AED) as a 4-decimal string (e.g., 1423500 -> "142.3500").
pub fn format_subfils(subfils: i64) -> String {
    let neg = subfils < 0;
    let abs = subfils.unsigned_abs();
    let whole = abs / (SUBFILS_PER_AED as u64);
    let frac = abs % (SUBFILS_PER_AED as u64);
    if neg {
        format!("-{whole}.{frac:04}")
    } else {
        format!("{whole}.{frac:04}")
    }
}

/// Formats integer satoshis (10^-8 units) as an 8-decimal string (e.g., 4500000 -> "0.04500000").
pub fn format_sats(sats: i64) -> String {
    let neg = sats < 0;
    let abs = sats.unsigned_abs();
    let whole = abs / (SATS_PER_UNIT as u64);
    let frac = abs % (SATS_PER_UNIT as u64);
    if neg {
        format!("-{whole}.{frac:08}")
    } else {
        format!("{whole}.{frac:08}")
    }
}

/// Exact decimal string parser with configurable fractional digits (zero float drift).
fn parse_fixed_decimal(raw: &str, decimals: usize) -> Result<i64, String> {
    let trimmed = raw.trim().replace(',', "");
    if trimmed.is_empty() {
        return Ok(0);
    }
    let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed.as_str())
    };
    let mut parts = body.split('.');
    let whole_str = parts.next().unwrap_or("");
    let frac_str = parts.next().unwrap_or("");
    if parts.next().is_some() {
        return Err(format!("invalid decimal format: {raw}"));
    }
    if whole_str.is_empty() && frac_str.is_empty() {
        return Err(format!("empty numeric value: {raw}"));
    }
    if !whole_str.chars().all(|c| c.is_ascii_digit())
        || !frac_str.chars().all(|c| c.is_ascii_digit())
    {
        return Err(format!("non-digit characters in decimal: {raw}"));
    }

    let whole: i128 = if whole_str.is_empty() {
        0
    } else {
        whole_str
            .parse::<i128>()
            .map_err(|e| format!("overflow parsing whole part: {e}"))?
    };

    let scale: i128 = 10_i128.pow(decimals as u32);
    let mut frac_padded = String::with_capacity(decimals);
    for ch in frac_str.chars().take(decimals) {
        frac_padded.push(ch);
    }
    while frac_padded.len() < decimals {
        frac_padded.push('0');
    }
    let frac: i128 = if frac_padded.is_empty() {
        0
    } else {
        frac_padded
            .parse::<i128>()
            .map_err(|e| format!("overflow parsing fractional part: {e}"))?
    };

    let mut total = whole
        .checked_mul(scale)
        .and_then(|w| w.checked_add(frac))
        .ok_or_else(|| format!("numeric overflow for {raw}"))?;
    if neg {
        total = -total;
    }
    i64::try_from(total).map_err(|_| format!("value out of i64 minor-unit range: {raw}"))
}

pub fn parse_aed_to_subfils(raw: &str) -> Result<i64, String> {
    parse_fixed_decimal(raw, 4)
}

pub fn parse_qty_to_sats(raw: &str) -> Result<i64, String> {
    parse_fixed_decimal(raw, 8)
}

/// Computes exact sub-fils value for `qty_sats` at `price_subfils` per 1.00000000 unit.
pub fn mul_qty_price_subfils(qty_sats: i64, price_subfils: i64) -> i64 {
    let prod = (qty_sats as i128).saturating_mul(price_subfils as i128);
    let denom = SATS_PER_UNIT as i128;
    // Round half away from zero for deterministic accounting consistency.
    let rounded = if prod >= 0 {
        (prod + denom / 2) / denom
    } else {
        (prod - denom / 2) / denom
    };
    i64::try_from(rounded).unwrap_or(i64::MAX)
}

/// Computes exact per-unit price in sub-fils given total sub-fils and qty_sats.
pub fn div_value_by_qty_subfils(total_subfils: i64, qty_sats: i64) -> i64 {
    if qty_sats <= 0 {
        return 0;
    }
    let num = (total_subfils as i128).saturating_mul(SATS_PER_UNIT as i128);
    let den = qty_sats as i128;
    let rounded = if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    };
    i64::try_from(rounded).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_aed_and_sats_roundtrip() -> Result<(), String> {
        assert_eq!(parse_aed_to_subfils("142.35")?, 1_423_500);
        assert_eq!(format_subfils(1_423_500), "142.3500");
        assert_eq!(format_subfils(-500), "-0.0500");
        assert_eq!(parse_qty_to_sats("0.045")?, 4_500_000);
        assert_eq!(format_sats(4_500_000), "0.04500000");
        assert_eq!(mul_qty_price_subfils(100_000_000, 325_000_0000), 325_000_0000);
        assert_eq!(mul_qty_price_subfils(50_000_000, 10_000_0000), 5_000_0000);
        Ok(())
    }
}
