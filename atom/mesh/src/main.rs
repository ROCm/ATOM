use clap::Parser;
use mesh::{
    cliargs::{filter_prefill_args_from, parse_prefill_args, Cli, Commands},
    core::runtime::build_runtime,
    server, version,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    for arg in &args {
        if arg == "--version" || arg == "-V" {
            println!("{}", version::get_version_string());
            return Ok(());
        }
        if arg == "--version-verbose" {
            println!("{}", version::get_verbose_version_string());
            return Ok(());
        }
    }

    let prefill_urls = parse_prefill_args();
    let filtered_args = filter_prefill_args_from(&args);
    let cli = Cli::parse_from(filtered_args);
    let cli_args = match cli.command {
        Some(Commands::Launch { args }) => args,
        None => cli.router_args,
    };

    println!("Atomesh starting...");
    println!("Host: {}:{}", cli_args.host, cli_args.port);
    let mode_str = if cli_args.pd_disaggregation {
        "PD Disaggregated".to_string()
    } else {
        format!("Regular ({})", cli_args.backend)
    };
    println!("Mode: {}", mode_str);
    println!("Policy: {}", cli_args.policy);

    if cli_args.pd_disaggregation && !prefill_urls.is_empty() {
        println!("Prefill nodes: {:?}", prefill_urls);
        println!("Decode nodes: {:?}", cli_args.decode);
    }

    let router_config = cli_args.to_router_config(prefill_urls)?;
    router_config.validate()?;
    let server_config = cli_args.to_server_config(router_config);
    raise_open_files_limit();
    let runtime = build_runtime()?;
    runtime.block_on(async move { server::startup(server_config).await })?;
    Ok(())
}

/// Raise the soft open-files limit to the hard one. The router holds a client
/// connection, a prefill connection and a decode connection per request in
/// flight: at 512 concurrent requests the common 1024 soft limit runs out, and
/// every decode leg after it fails to connect, leaving its prefilled KV held
/// on P.
fn raise_open_files_limit() {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit/setrlimit only read and write the struct passed.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) == 0 && lim.rlim_cur < lim.rlim_max {
            let before = lim.rlim_cur;
            lim.rlim_cur = lim.rlim_max;
            if libc::setrlimit(libc::RLIMIT_NOFILE, &lim) == 0 {
                println!("Open files limit: {before} -> {}", lim.rlim_cur);
            }
        }
    }
}
