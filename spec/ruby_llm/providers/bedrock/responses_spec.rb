# frozen_string_literal: true

require 'spec_helper'

class BedrockResponsesWeather < RubyLLM::Tool
  description 'Looks up the current weather for a city'
  parameter :city, description: 'City name'

  def execute(city:)
    "Sunny in #{city}"
  end
end

RSpec.describe RubyLLM::Providers::Bedrock::Responses do
  let(:context) do
    RubyLLM.context do |config|
      config.bedrock_api_key = 'key'
      config.bedrock_secret_key = 'secret'
      config.bedrock_region = 'us-east-1'
      config.max_retries = 0
    end
  end
  let(:model_id) { 'us.openai.gpt-5.6-luna' }
  let(:runtime) { 'https://bedrock-runtime.us-east-1.amazonaws.com' }
  let(:chat) { context.chat(model: model_id, provider: :bedrock) }
  let(:reply) do
    {
      id: 'resp_1',
      object: 'response',
      status: 'completed',
      model: model_id,
      output: [
        {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          status: 'completed',
          content: [{ type: 'output_text', text: 'Hi' }]
        }
      ],
      usage: {
        input_tokens: 10,
        output_tokens: 4,
        input_tokens_details: { cached_tokens: 3, cache_write_tokens: 2 },
        output_tokens_details: { reasoning_tokens: 1 }
      }
    }
  end

  def stub_responses(response: nil, &matcher)
    matcher ||= proc { true }
    stub = stub_request(:post, "#{runtime}/openai/v1/responses").with(&matcher)
    if response.respond_to?(:call)
      stub.to_return(response)
    else
      stub.to_return(
        body: (response || reply).to_json,
        headers: { 'Content-Type' => 'application/json' }
      )
    end
  end

  def stub_sse(*events)
    stub_request(:post, "#{runtime}/openai/v1/responses")
      .with { |req| JSON.parse(req.body)['stream'] == true }
      .to_return(body: sse(*events), headers: { 'Content-Type' => 'text/event-stream' })
  end

  def sse(*events)
    events.map { |event| "data: #{event.to_json}\n\n" }.join
  end

  describe 'request body' do
    it 'renders a stateless Responses payload with encrypted reasoning included' do
      chat.ask_later('Say OK.')
      payload = chat.render

      expect(payload).to include(
        model: model_id,
        store: false,
        include: ['reasoning.encrypted_content']
      )
      expect(payload[:input].first).to include(role: 'user', content: 'Say OK.')
    end

    it 'posts to /openai/v1/responses signed for the bedrock service' do
      request = stub_responses do |req|
        req.headers['Authorization'].include?('/bedrock/aws4_request') &&
          req.headers['X-Amz-Content-Sha256'] == Digest::SHA256.hexdigest(req.body)
      end

      chat.ask('Hi')

      expect(request).to have_been_requested
    end

    it 'sends chat and configured headers, such as Bedrock Guardrails headers, with the signed request' do
      context.config.request_headers = { 'X-Team' => 'search' }
      request = stub_request(:post, "#{runtime}/openai/v1/responses")
                .with(headers: { 'X-Amzn-Bedrock-GuardrailIdentifier' => 'gr-1',
                                 'X-Amzn-Bedrock-GuardrailVersion' => '1', 'X-Team' => 'search' }) do |req|
                  req.headers['Authorization'].include?('/bedrock/aws4_request')
                end
                .to_return(body: reply.to_json, headers: { 'Content-Type' => 'application/json' })

      chat.with_headers('X-Amzn-Bedrock-GuardrailIdentifier' => 'gr-1', 'X-Amzn-Bedrock-GuardrailVersion' => '1')
          .ask('Hi')

      expect(request).to have_been_requested
    end

    it 'uses client-side tool_search for deferred tools instead of OpenAI native tool_search' do
      body = nil
      request = stub_responses { |req| body = JSON.parse(req.body) }

      chat.with_tools(BedrockResponsesWeather, defer: true).ask('Weather in Berlin?')

      expect(request).to have_been_requested
      expect(body['tools']).to contain_exactly(include('type' => 'function', 'name' => 'tool_search'))
    end

    it 'sends remote images as base64 data URIs because Bedrock does not fetch URLs' do
      image = File.binread(File.expand_path('../../../fixtures/ruby.png', __dir__))
      stub_request(:get, 'https://example.com/ruby').to_return(body: image, headers: { 'Content-Type' => 'image/png' })
      chat.ask_later('What is this?', with: RubyLLM::Attachment.new('https://example.com/ruby', resolution: :high))

      part = chat.render[:input].first[:content].find { |block| block[:type] == 'input_image' }

      expect(part).to eq(type: 'input_image', image_url: "data:image/png;base64,#{Base64.strict_encode64(image)}",
                         detail: 'high')
    end

    it 'keeps oversized PDFs inline when auto_upload_large_files is enabled' do
      context.config.auto_upload_large_files = true
      context.config.bedrock_batch_s3_uri = 's3://ruby-llm-batches/test'
      pdf = RubyLLM::Attachment.new(File.expand_path('../../../fixtures/sample.pdf', __dir__))
      allow(pdf).to receive(:byte_size).and_return(RubyLLM::Protocols::Responses::Chat::OPENAI_INLINE_FILE_LIMIT + 1)
      body = nil
      stub_responses { |req| body = JSON.parse(req.body) }

      chat.ask('Summarize this PDF', with: pdf)

      part = body['input'].first['content'].find { |block| block['type'] == 'input_file' }
      expect(part).to include('filename' => 'sample.pdf', 'file_data' => start_with('data:application/pdf;base64,'))
      expect(part).not_to have_key('file_id')
    end

    %i[web_search web_fetch].each do |name|
      it "sends AWS Web Search for :#{name}" do
        chat.with_provider_tools(name).ask_later('News?')

        expect(chat.render[:tools]).to eq([{ type: 'web_search' }])
      end
    end

    it 'merges alias options into AWS Web Search' do
      chat.with_provider_tools(web_fetch: { external_web_access: false }).ask_later('Open the page.')

      expect(chat.render[:tools]).to eq([{ type: 'web_search', external_web_access: false }])
    end

    it 'passes a raw provider tool Hash through unchanged' do
      tool = { type: 'web_search', external_web_access: false }
      chat.with_provider_tools(tool).ask_later('News?')

      expect(chat.render[:tools]).to eq([tool])
    end

    %i[file_search code_execution image_generation mcp].each do |name|
      it "rejects :#{name}, which Bedrock Runtime does not run, before sending a request" do
        expect { chat.with_provider_tools(name).ask('News?') }
          .to raise_error(RubyLLM::UnsupportedServerToolError,
                          /no server tool alias :#{name}\. Known aliases: :web_search, :web_fetch\./)
      end
    end

    it 'renders thinking effort, reasoning summary, and structured output' do
      schema = {
        type: 'object',
        properties: { answer: { type: 'string' } },
        required: ['answer'],
        additionalProperties: false
      }
      chat.with_thinking(effort: :low, display: :summarized).with_schema(schema).ask_later('Answer concisely.')
      payload = chat.render

      expect(payload[:reasoning]).to eq(effort: 'low', summary: 'auto')
      expect(payload[:text]).to match(format: include(type: 'json_schema', schema: include(type: 'object')))
    end

    it 'turns reasoning off with with_thinking(false)' do
      chat.with_thinking(false).ask_later('Say OK.')

      expect(chat.render[:reasoning]).to eq(effort: 'none')
    end

    it 'sends the prompt cache key, the 30-minute lifetime, and explicit breakpoints' do
      body = nil
      stub_responses { |req| body = JSON.parse(req.body) }

      chat.with_caching(key: 'cache-key', ttl: 1800, mode: :explicit)
          .with_instructions('Reference data.', cache_until_here: true)
          .ask('Answer concisely.')

      expect(body).to include('prompt_cache_key' => 'cache-key',
                              'prompt_cache_options' => { 'mode' => 'explicit', 'ttl' => '30m' })
      expect(body['input'].first).to include(
        'role' => 'system',
        'content' => [include('text' => 'Reference data.', 'prompt_cache_breakpoint' => { 'mode' => 'explicit' })]
      )
    end

    it 'compacts with its own summary instead of sending context_management' do
      chat.with_compaction(at: 1000).ask_later('Say OK.')

      expect(chat.render).not_to have_key(:context_management)
    end

    it 'keeps a custom bedrock_api_base gateway path prefix' do
      context.config.bedrock_api_base = 'https://gateway.example.com/bedrock'
      request = stub_request(:post, 'https://gateway.example.com/bedrock/openai/v1/responses')
                .with { |req| req.headers['Authorization'].include?('/bedrock/aws4_request') }
                .to_return(body: reply.to_json, headers: { 'Content-Type' => 'application/json' })

      context.chat(model: model_id, provider: :bedrock).ask('Hi')

      expect(request).to have_been_requested
    end
  end

  describe 'responses' do
    it 'parses text, echoed inference profile model id, and cache/reasoning usage' do
      stub_responses

      response = chat.ask('Hi')

      expect(response).to have_attributes(content: 'Hi', model_id: model_id, finish_reason: :stop)
      expect(response.tokens).to have_attributes(input: 5, output: 4, cache_read: 3, cache_write: 2, thinking: 1)
    end

    it 'keeps the called inference profile when Bedrock echoes the foundation model id' do
      stub_responses(response: reply.merge(model: 'openai.gpt-5.6-luna'))

      expect(chat.ask('Hi').model_id).to eq(model_id)
    end

    it 'parses reasoning summaries and replays encrypted reasoning across turns' do
      first_reply = reply.merge(
        output: [
          {
            id: 'rs_1',
            type: 'reasoning',
            encrypted_content: 'enc_blob_1',
            summary: [{ type: 'summary_text', text: 'Thought through the math.' }]
          },
          {
            id: 'msg_1',
            type: 'message',
            role: 'assistant',
            status: 'completed',
            content: [{ type: 'output_text', text: '4' }]
          }
        ]
      )
      second_body = nil
      stub_responses(response: first_reply)

      first = chat.ask('2 + 2?')
      expect(first.thinking).to have_attributes(text: 'Thought through the math.', signature: 'enc_blob_1')

      stub_responses { |req| second_body = JSON.parse(req.body) }
      chat.ask('And plus 1?')

      expect(second_body['input']).to include(
        include('type' => 'reasoning', 'encrypted_content' => 'enc_blob_1')
      )
    end

    it 'leaves out reasoning a Converse turn produced, which Responses refuses as encrypted reasoning' do
      stub_request(:post, "#{runtime}/model/#{model_id}/converse")
        .to_return(headers: { 'Content-Type' => 'application/json' },
                   body: { output: { message: { role: 'assistant',
                                                content: [{ reasoningContent: { redactedContent: 'Q09OVkVSU0U=' } },
                                                          { text: 'Hi' }] } },
                           stopReason: 'end_turn', usage: { inputTokens: 3, outputTokens: 1 } }.to_json)
      converse = context.chat(model: model_id, provider: :bedrock, protocol: :converse)
      expect(converse.ask('Hi').thinking.signature).to eq('Q09OVkVSU0U=')
      body = nil
      stub_responses { |req| body = JSON.parse(req.body) }

      converse.with_model(model_id, provider: :bedrock).ask('Again')

      expect(body['input']).not_to include(include('type' => 'reasoning'))
      expect(body['input']).to include(include('role' => 'assistant', 'content' => [include('text' => 'Hi')]))
    end

    it 'streams Server-Sent Events with the called profile and the encrypted reasoning' do
      stub_sse(
        { type: 'response.created', response: { id: 'resp_1', model: model_id, status: 'in_progress' } },
        { type: 'response.reasoning_summary_text.delta', output_index: 0, summary_index: 0, delta: 'Thinking...' },
        { type: 'response.output_item.done', output_index: 0,
          item: { id: 'rs_1', type: 'reasoning', encrypted_content: 'enc_1',
                  summary: [{ type: 'summary_text', text: 'Thinking...' }] } },
        { type: 'response.output_text.delta', output_index: 1, content_index: 0, delta: 'Hel' },
        { type: 'response.output_text.delta', output_index: 1, content_index: 0, delta: 'lo' },
        {
          type: 'response.completed',
          response: reply.merge(
            model: 'openai.gpt-5.6-luna',
            output: [
              {
                id: 'rs_1',
                type: 'reasoning',
                encrypted_content: 'enc_1',
                summary: [{ type: 'summary_text', text: 'Thinking...' }]
              },
              {
                id: 'msg_1',
                type: 'message',
                role: 'assistant',
                status: 'completed',
                content: [{ type: 'output_text', text: 'Hello' }]
              }
            ]
          )
        }
      )
      chunks = []

      response = chat.ask('Hi') { |chunk| chunks << chunk }

      expect(chunks.filter_map(&:content).join).to eq('Hello')
      expect(chunks.filter_map { |chunk| chunk.thinking&.text }.join).to eq('Thinking...')
      expect(chunks.last.model_id).to eq(model_id)
      expect(response).to have_attributes(content: 'Hello', finish_reason: :stop, model_id: model_id)
      expect(response.thinking).to have_attributes(text: 'Thinking...', signature: 'enc_1')
      expect(response.tokens).to have_attributes(input: 5, output: 4, cache_read: 3, cache_write: 2, thinking: 1)
    end

    it 'keeps the called profile on a streamed response.incomplete' do
      stub_sse(
        { type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: 'Hel' },
        { type: 'response.incomplete',
          response: reply.merge(model: 'openai.gpt-5.6-luna', status: 'incomplete',
                                incomplete_details: { reason: 'max_output_tokens' },
                                output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'incomplete',
                                           content: [{ type: 'output_text', text: 'Hel' }] }]) }
      )

      response = chat.ask('Hi') { |_chunk| nil }

      expect(response).to have_attributes(content: 'Hel', finish_reason: :max_tokens, model_id: model_id)
    end

    it 'executes client-side tool calls and sends function_call_output on the next turn' do
      tool_call_reply = reply.merge(
        output: [
          {
            id: 'fc_1',
            type: 'function_call',
            call_id: 'call_weather_1',
            name: 'bedrock_responses_weather',
            arguments: '{"city":"Berlin"}'
          }
        ]
      )
      final_reply = reply.merge(
        output: [
          {
            id: 'msg_2',
            type: 'message',
            role: 'assistant',
            status: 'completed',
            content: [{ type: 'output_text', text: 'It is sunny in Berlin.' }]
          }
        ]
      )
      bodies = []
      stub_responses(response: lambda do |req|
        bodies << JSON.parse(req.body)
        body = bodies.size == 1 ? tool_call_reply : final_reply
        { status: 200, headers: { 'Content-Type' => 'application/json' }, body: body.to_json }
      end)

      response = chat.with_tools(BedrockResponsesWeather).ask('Weather in Berlin?')

      expect(response.content).to eq('It is sunny in Berlin.')
      expect(bodies.size).to eq(2)
      expect(bodies.last['input']).to include(
        include('type' => 'function_call', 'call_id' => 'call_weather_1', 'name' => 'bedrock_responses_weather'),
        include('type' => 'function_call_output', 'call_id' => 'call_weather_1', 'output' => 'Sunny in Berlin')
      )
    end

    it 're-signs retried requests with a fresh timestamp and updated credentials' do
      context.config.max_retries = 1
      context.config.retry_interval = 0
      context.config.retry_interval_randomness = 0
      clock = { now: Time.utc(2026, 11, 30, 12, 0, 0) }
      allow(Time).to receive(:now) { clock[:now] }
      creds_struct = Struct.new(:access_key_id, :secret_access_key, :session_token, keyword_init: true)
      attempts = []
      cred_provider = Object.new
      cred_provider.define_singleton_method(:credentials) do
        token = attempts.empty? ? 'token-1' : 'token-2'
        creds_struct.new(access_key_id: 'key', secret_access_key: 'secret', session_token: token)
      end
      context.config.bedrock_credential_provider = cred_provider
      stub_responses(response: lambda do |req|
        attempts << req
        if attempts.size > 1
          return { status: 200, headers: { 'Content-Type' => 'application/json' }, body: reply.to_json }
        end

        clock[:now] += 360
        raise Net::ReadTimeout
      end)

      expect(chat.ask('Hi').content).to eq('Hi')
      expect(attempts.map { |req| req.headers['X-Amz-Date'] }).to eq(%w[20261130T120000Z 20261130T120600Z])
      expect(attempts.map { |req| req.headers['X-Amz-Security-Token'] }).to eq(%w[token-1 token-2])
      expect(attempts.first.headers['Authorization']).not_to eq(attempts.last.headers['Authorization'])
    end
  end

  describe 'errors' do
    it 'maps an AWS throttling error to RateLimitError' do
      stub_request(:post, "#{runtime}/openai/v1/responses")
        .to_return(status: 429,
                   headers: { 'Content-Type' => 'application/json', 'x-amzn-errortype' => 'ThrottlingException' },
                   body: { message: 'Rate exceeded' }.to_json)

      expect { chat.ask('Hi') }.to raise_error(RubyLLM::RateLimitError, /Rate exceeded/)
    end

    it 'maps an OpenAI-shaped HTTP 400 to BadRequestError' do
      stub_request(:post, "#{runtime}/openai/v1/responses")
        .to_return(status: 400, headers: { 'Content-Type' => 'application/json' },
                   body: { error: { message: 'Invalid model', type: 'invalid_request_error' } }.to_json)

      expect { chat.ask('Hi') }.to raise_error(RubyLLM::BadRequestError, /Invalid model/)
    end

    it 'raises the error a failed response reports' do
      stub_responses(response: { status: 'failed', error: { code: 'too_many_requests', message: 'Slow down' } })

      expect { chat.ask('Hi') }.to raise_error(RubyLLM::RateLimitError, /Slow down/)
    end

    it 'raises the error a streamed response.failed reports' do
      stub_request(:post, "#{runtime}/openai/v1/responses")
        .to_return(body: sse({ type: 'response.failed',
                               response: { error: { code: 'server_error', message: 'Upstream failure' } } }),
                   headers: { 'Content-Type' => 'text/event-stream' })

      expect { chat.ask('Hi') { |_chunk| nil } }.to raise_error(RubyLLM::ServerError, /Upstream failure/)
    end
  end

  describe 'protocol override' do
    it 'keeps Converse available via protocol: :converse and config.bedrock_protocol' do
      converse = context.chat(model: model_id, provider: :bedrock, protocol: :converse)
      converse.ask_later('Say OK.')
      expect(converse.render).to include(:messages, :inferenceConfig)
      expect(converse.render).not_to include(:input)

      context.config.bedrock_protocol = :converse
      configured = context.chat(model: model_id, provider: :bedrock)
      configured.ask_later('Say OK.')
      expect(configured.render).to include(:messages, :inferenceConfig)
    end

    it 'sends an OpenAI system inference profile ARN through Responses with protocol: :responses' do
      arn = 'arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-5.6-sol'
      default_chat = context.chat(model: arn, provider: :bedrock, assume_model_exists: true)
      default_chat.ask_later('Say OK.')
      expect(default_chat.render).to include(:messages, :inferenceConfig)

      explicit = context.chat(model: arn, provider: :bedrock, protocol: :responses, assume_model_exists: true)
      explicit.ask_later('Say OK.')
      expect(explicit.render).to include(model: arn, store: false)
    end
  end

  describe 'batches' do
    before do
      context.config.bedrock_batch_s3_uri = 's3://ruby-llm-batches/test'
      context.config.bedrock_batch_role_arn = 'arn:aws:iam::123456789012:role/BedrockBatch'
    end

    it 'rejects Responses-routed chats before uploading to S3 and points callers to protocol: :converse' do
      chat.ask_later('Say OK.')

      expect { RubyLLM.batch([chat]) }
        .to raise_error(RubyLLM::Error, 'Bedrock batch requests do not support the Responses protocol; ' \
                                        'pass protocol: :converse')
    end

    it 'rejects Mantle Responses chats without the protocol: :converse hint' do
      mantle = context.chat(model: 'openai.gpt-oss-20b', provider: :bedrock).ask_later('Say OK.')

      expect { RubyLLM.batch([mantle]) }
        .to raise_error(RubyLLM::Error, 'Bedrock batch requests do not support the Responses protocol')
    end

    it 'leaves out the hint when a batch mixes Bedrock Runtime and Mantle Responses chats' do
      mantle = context.chat(model: 'openai.gpt-oss-20b', provider: :bedrock).ask_later('Say OK.')

      expect { RubyLLM.batch([chat.ask_later('Say OK.'), mantle]) }
        .to raise_error(RubyLLM::Error, 'Bedrock batch requests do not support the Responses protocol')
    end

    it 'submits Converse batches when protocol: :converse is passed explicitly' do
      converse = context.chat(model: model_id, provider: :bedrock, protocol: :converse).ask_later('Say OK.')
      uploaded_body = nil
      allow(converse.provider).to receive(:upload_file) { |io, **| uploaded_body = io.string }
      job_arn = 'arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc123'
      create_request = stub_request(:post, 'https://bedrock.us-east-1.amazonaws.com/model-invocation-job')
                       .with { |req| JSON.parse(req.body)['modelInvocationType'] == 'Converse' }
                       .to_return(body: { jobArn: job_arn }.to_json, headers: { 'Content-Type' => 'application/json' })
      stub_request(:get, "https://bedrock.us-east-1.amazonaws.com/model-invocation-job/#{URI.encode_www_form_component(job_arn)}")
        .to_return(body: { jobArn: job_arn, status: 'Submitted' }.to_json,
                   headers: { 'Content-Type' => 'application/json' })

      batch = RubyLLM.batch([converse])

      expect(batch.id).to eq(job_arn)
      expect(create_request).to have_been_requested
      expect(JSON.parse(uploaded_body)['modelInput']).to include('messages')
      expect(JSON.parse(uploaded_body)['modelInput']).not_to have_key('input')
    end
  end

  describe 'live responses chat', :live do
    before { skip_without_cassette_or_key('AWS_ACCESS_KEY_ID') }

    def live_chat
      RubyLLM.chat(model: 'us.openai.gpt-5.6-luna', provider: :bedrock)
    end

    it 'chats through bedrock-runtime Responses' do
      response = live_chat.ask('Say OK and nothing else.')

      expect(response.content).to include('OK')
      expect(response.model_id).to eq('us.openai.gpt-5.6-luna')
      expect(response.tokens.input).to be_positive
      expect(response.tokens.output).to be_positive
    end

    it 'streams SSE through bedrock-runtime Responses' do
      chunks = []
      response = live_chat.ask('Count from 1 to 3.') { |chunk| chunks << chunk }

      expect(chunks).not_to be_empty
      expect(chunks.filter_map(&:content).join).not_to be_empty
      expect(response.content).to include('3')
      expect(response.model_id).to eq('us.openai.gpt-5.6-luna')
      expect(response.finish_reason).to eq(:stop)
    end

    it 'calls tools through bedrock-runtime Responses' do
      response = live_chat.with_tools(BedrockResponsesWeather)
                          .ask("What's the weather in Berlin? Use the weather tool.")

      expect(response.content).to match(/sunny/i)
    end
  end
end
