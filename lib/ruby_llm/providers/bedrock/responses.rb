# frozen_string_literal: true

module RubyLLM
  module Providers
    class Bedrock
      # The OpenAI Responses API on the bedrock-runtime endpoint, which
      # serves closed-weight OpenAI GPT cross-region inference profiles.
      # Unlike Converse, it carries Responses features such as explicit
      # prompt caching and reasoning summaries on the standard runtime host.
      class Responses < Protocols::Responses
        def completion_url
          'openai/v1/responses'
        end

        def provider_file_references?
          false
        end

        # Bedrock Runtime does not offer server-side tools (web_search,
        # file_search, code_interpreter, or mcp) on the Responses endpoint.
        def server_tool_aliases = nil

        # Bedrock Runtime accepts { type: "tool_search" } with HTTP 200 but
        # strips defer_loading and eagerly exposes every tool, so Chat brings
        # its own search for deferred tools.
        def tool_search?
          false
        end

        # Bedrock Runtime rejects http/https image URLs (accepts only data:
        # or s3://), so remote images travel inline as base64 data URIs.
        def render_image(image, image_url: image.for_llm, **)
          super
        end

        # Bedrock Runtime intermittently echoes the bare foundation model ID
        # instead of the cross-region inference profile that was called; keep
        # the called profile so pricing and the transcript stay consistent.
        def parse_completion_body(data, raw:)
          super(data.merge('model' => called_model_id(data['model'])), raw:)
        end

        private

        def chunk(content: nil, **attributes)
          super(content:, **attributes, model: called_model_id(attributes[:model]))
        end

        def called_model_id(named)
          named && (@model&.id || named)
        end
      end
    end
  end
end
